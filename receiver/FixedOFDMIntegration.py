"""OFDM IQ 整数运算路径；NumPy 浮点仅用于存储反量化结果与诊断。"""
import numpy as np


def operation_module(owner, stage=None):
    ctx = owner.fixed_context
    if stage and ctx.module_enabled(stage) and ctx.arithmetic_level(stage) == "operation":
        return stage
    mid = owner.fixed_module_id
    if ctx.module_enabled(mid) and ctx.arithmetic_level(mid) == "operation":
        return mid
    return None


def smooth_response(owner, response, mid):
    ctx = owner.fixed_context
    taps = min(max(owner.response_taps, 0), owner.n_subcarriers)
    if taps in (0, owner.n_subcarriers):
        return response
    impulse = ctx.fft(response, mid, inverse=True, input_role="matrix", output_role="matrix")
    power = np.real(ctx.mul(impulse, np.conj(impulse), mid, role="product",
                            a_role="matrix", b_role="matrix", node=mid + ".smoothing_power"))
    # 滑动窗口只比较累加后的定点能量，不使用浮点卷积。
    windows = np.stack([np.roll(power, -index) for index in range(taps)])
    energy = ctx.sum(windows, mid, axis=0, input_role="product", node=mid + ".window_energy")
    keep = (int(np.argmax(energy)) + np.arange(taps)) % owner.n_subcarriers
    truncated = np.zeros_like(impulse)
    truncated[keep] = impulse[keep]
    return ctx.fft(truncated, mid, input_role="matrix", output_role="matrix")


def estimate_frame(owner, grid, frame_index, frame_num, mid):
    ctx = owner.fixed_context
    count = grid.shape[1] // frame_num
    pilots = np.stack([grid[:, frame_index * count + p] for p in owner.pilot_indexes])
    direct = np.empty(owner.n_subcarriers, complex)
    image = np.empty_like(direct)
    conditions, residuals = [], []
    for k, mirror in enumerate(owner.mirror_indexes):
        design = ctx.quantize(np.column_stack((owner.pilot_sequences[:, k],
                              np.conj(owner.pilot_sequences[:, mirror]))), mid, "coefficient")
        hermitian = design.conj().T
        gram = ctx.matmul(hermitian, design, mid, a_role="coefficient", b_role="coefficient",
                          node=mid + ".iq_estimation_gram")
        rhs = ctx.matmul(hermitian, pilots[:, k, None], mid, a_role="coefficient", b_role="input",
                         node=mid + ".iq_estimation_rhs")
        regularized = ctx.add(gram, owner.estimation_ridge * np.eye(2), mid, role="matrix",
                              a_role="matrix", b_role="matrix", node=mid + ".iq_estimation_ridge")
        coefficients = ctx.solve(regularized, rhs, mid, node=mid + ".iq_estimation_solve")
        direct[k], image[k] = coefficients[:, 0]
        prediction = ctx.matmul(design, coefficients, mid, role="matrix",
                                a_role="coefficient", b_role="matrix")[:, 0]
        residual = ctx.add(pilots[:, k], -prediction, mid, role="matrix",
                           a_role="input", b_role="matrix")
        # 以下仅作报告，不反馈到估计或均衡。
        conditions.append(float(np.linalg.cond(gram)))
        residuals.append(float(np.mean(np.abs(residual) ** 2)))
    return smooth_response(owner, direct, mid), smooth_response(owner, image, mid), {
        "design_condition_max": float(np.max(conditions)),
        "design_condition_mean": float(np.mean(conditions)),
        "pilot_residual_power": float(np.mean(residuals)),
        "estimation_arithmetic": "operation",
    }


def equalize_frame(owner, received, direct, image, mid):
    ctx = owner.fixed_context
    output = np.zeros_like(received)
    processed = set()
    conditions = []
    for k, mirror in enumerate(owner.mirror_indexes):
        if k in processed:
            continue
        matrix = ctx.quantize(np.array([[direct[k], image[k]],
                    [np.conj(image[mirror]), np.conj(direct[mirror])]]), mid, "matrix")
        # 条件数仅为诊断；整数矩阵求解在量化后奇异时明确报错，绝不回退浮点。
        conditions.append(float(np.linalg.cond(matrix)))
        hermitian = matrix.conj().T
        gram = ctx.matmul(hermitian, matrix, mid, a_role="matrix", b_role="matrix",
                          node=mid + ".iq_equalizer_gram")
        gram = ctx.add(gram, owner.equalizer_ridge * np.eye(2), mid, role="matrix",
                       a_role="matrix", b_role="matrix", node=mid + ".iq_equalizer_ridge")
        inverse = ctx.solve(gram, hermitian, mid, node=mid + ".iq_equalizer_solve")
        observation = np.vstack((received[k], np.conj(received[mirror])))
        recovered = ctx.matmul(inverse, observation, mid, role="output",
                               a_role="matrix", b_role="input", node=mid + ".iq_recovered")
        output[k] = recovered[0]
        if mirror != k:
            output[mirror] = np.conj(recovered[1])
        processed.update((k, int(mirror)))
    return output, {
        "pair_condition_max": float(np.max(conditions)),
        "pair_condition_mean": float(np.mean(conditions)),
        "fallback_pair_count": 0,
        "equalizer_arithmetic": "operation",
        "singular_matrix_policy": "error",
        "condition_limit_exceeded": int(np.count_nonzero(np.asarray(conditions) > owner.condition_limit)),
    }


def track_common_phase(owner, grid, mid):
    ctx = owner.fixed_context
    pilots = sorted(owner.pilot_indexes)
    output = np.array(grid, copy=True)
    n = len(pilots)
    # 自变量来自配置，整数设计矩阵的和与行列式可精确预计算。
    sum_x = sum(pilots)
    sum_xx = sum(x * x for x in pilots)
    determinant = n * sum_xx - sum_x * sum_x
    for frame in range(owner.frame_num):
        phases = []
        for pilot in pilots:
            col = frame * owner.N_SYM + pilot
            products = ctx.mul(output[:, col], np.conj(owner.pilot_reference_by_index[pilot]), mid,
                               role="product", a_role="output", b_role="coefficient")
            correlation = ctx.sum(products, mid, input_role="product")
            phases.append(float(ctx.angle(correlation, mid, node=mid + ".iq_pilot_phase")))
        # 相位展开直接在整数码值上选择 2π 分支，不调用浮点 unwrap。
        if ctx.format_for(mid, "phase").maximum < 2 * np.pi:
            raise ValueError("IQ 相位格式无法表示 2π，请增加整数位")
        encoded = ctx.operand(np.asarray(phases), mid, "phase")
        period = int(ctx.operand(2 * np.pi, mid, "phase").real)
        if period <= 0:
            raise ValueError("IQ 相位格式无法表示 2π，请增加整数位")
        codes = [int(encoded.real[0])]
        previous_raw = codes[0]
        for raw in encoded.real[1:]:
            delta = int(raw) - previous_raw
            while 2 * delta > period:
                delta -= period
            while 2 * delta < -period:
                delta += period
            codes.append(codes[-1] + delta)
            previous_raw = int(raw)
        from fixedpoint import arithmetic as ar
        unwrapped = ar.from_scaled(np.asarray(codes, dtype=object), None,
                                   encoded.format.fractional_length, encoded.format,
                                   ctx._event(mid + ".iq_phase_unwrap")).dequantize()
        sum_y = ctx.sum(unwrapped, mid, input_role="phase")
        if n > 1:
            xy = ctx.mul(np.asarray(pilots), unwrapped, mid, role="accumulator",
                         a_role="index", b_role="phase")
            sum_xy = ctx.sum(xy, mid, input_role="accumulator")
            numerator = ctx.add(ctx.mul(n, sum_xy, mid, role="accumulator", a_role="index", b_role="accumulator"),
                                -ctx.mul(sum_x, sum_y, mid, role="accumulator", a_role="index", b_role="accumulator"),
                                mid, role="accumulator", a_role="accumulator", b_role="accumulator")
            slope = ctx.div(numerator, determinant, mid, role="phase",
                            a_role="accumulator", b_role="index", node=mid + ".iq_phase_slope")
        else:
            slope = 0.0
        numerator = ctx.add(sum_y, -ctx.mul(sum_x, slope, mid, role="accumulator",
                            a_role="index", b_role="phase"), mid, role="accumulator",
                            a_role="accumulator", b_role="accumulator")
        intercept = ctx.div(numerator, n, mid, role="phase", a_role="accumulator", b_role="index")
        phases = ctx.add(intercept, ctx.mul(np.arange(owner.N_SYM), slope, mid, role="phase",
                         a_role="index", b_role="phase"), mid, role="phase", a_role="phase", b_role="phase")
        rotation = ctx.phasor(-phases, mid, node=mid + ".iq_phase_rotation")
        columns = slice(frame * owner.N_SYM, (frame + 1) * owner.N_SYM)
        output[:, columns] = ctx.mul(output[:, columns], rotation[None, :], mid,
                                     a_role="output", b_role="coefficient", node=mid + ".iq_phase_output")
    ctx.record_coverage(mid, "operation", "Integer pilot correlation/CORDIC/phase unwrap/linear regression/rotation")
    return output


def blind_whiten(owner, data_dict):
    ctx, mid = owner.fixed_context, owner.fixed_module_id
    if not owner.is_applicable():
        return data_dict
    signal = np.asarray(data_dict["signal_stream"], dtype=complex)
    if signal.ndim != 1 or len(signal) < 16:
        raise ValueError("盲 RX IQ 校正至少需要 16 个一维复采样点")
    signal = ctx.quantize(signal, mid, "input")
    trim = min(max(float(owner.params.get("iq_blind_covariance_trim_fraction", 0.2)), 0.0), 0.8)
    start = int(trim * len(signal))
    components = np.vstack((signal.real, signal.imag))
    samples = components[:, start:]
    def mean(values, input_role="input"):
        total = ctx.sum(values, mid, axis=-1, input_role=input_role)
        return ctx.div(total, values.shape[-1], mid, role="matrix",
                       a_role="accumulator", b_role="index")
    centered = ctx.add(samples, -mean(samples)[:, None], mid, role="matrix",
                       a_role="input", b_role="matrix")
    covariance = np.empty((2, 2))
    for row in range(2):
        for col in range(2):
            products = ctx.mul(centered[row], centered[col], mid, role="product", a_role="matrix", b_role="matrix")
            covariance[row, col] = mean(products, "product")
    a, b, d = covariance[0, 0], covariance[0, 1], covariance[1, 1]
    determinant = ctx.add(ctx.mul(a, d, mid, role="product", a_role="matrix", b_role="matrix"),
                          -ctx.mul(b, b, mid, role="product", a_role="matrix", b_role="matrix"),
                          mid, role="product", a_role="product", b_role="product")
    if determinant <= 0:
        raise np.linalg.LinAlgError("定点 IQ 协方差非正定，请增加精度或检查输入信号")
    root = ctx.sqrt(determinant, mid, role="matrix", input_role="product")
    trace = ctx.add(a, d, mid, role="matrix", a_role="matrix", b_role="matrix")
    twice_root = ctx.mul(2, root, mid, role="matrix", a_role="index", b_role="matrix")
    trace_root = ctx.add(trace, twice_root, mid, role="matrix", a_role="matrix", b_role="matrix")
    target = ctx.div(trace, 2, mid, role="matrix", a_role="matrix", b_role="index")
    scale = ctx.sqrt(ctx.mul(target, trace_root, mid, role="product", a_role="matrix", b_role="matrix"),
                     mid, role="matrix", input_role="product")
    shifted = ctx.add(covariance, root * np.eye(2), mid, role="matrix", a_role="matrix", b_role="matrix")
    whitening = ctx.solve(shifted, scale * np.eye(2), mid, node=mid + ".whitening_solve")
    centered_all = ctx.add(components, -mean(components)[:, None], mid, role="matrix", a_role="input", b_role="matrix")
    corrected = np.vstack([ctx.sum(ctx.mul(whitening[row, :, None], centered_all, mid, role="product",
                              a_role="matrix", b_role="matrix"), mid, axis=0, role="output", input_role="product")
                           for row in range(2)])
    compensated = corrected[0] + 1j * corrected[1]
    owner.diagnostics = {"input_covariance": covariance, "output_covariance": corrected @ corrected.T / len(signal),
                         "whitening_matrix": whitening, "input_condition_number": float(np.linalg.cond(covariance)),
                         "covariance_trim_fraction": trim, "arithmetic": "operation", "singular_matrix_policy": "error"}
    ctx.record_coverage(mid, "operation", "Integer mean/covariance/SPD 2x2 inverse square root/whitening")
    return dict(data_dict, signal_stream=compensated, signal_length=len(signal),
                duration_seconds=len(signal) / data_dict["sample_rate_Hz"],
                iq_frontend_compensation_method="blind_rx_whitening", iq_blind_diagnostics=owner.diagnostics)
