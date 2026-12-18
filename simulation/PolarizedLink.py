"""Platform execution path for the explicitly frequency-equivalent research model."""
import numpy as np

from fixedpoint.context import FixedPointContext
from transmitter.DataProcesser import BitStreamProcessor
from transmitter.Scrambler import Scrambler
from transmitter.Encoder import Encoder
from transmitter.Modulator import THzModulator
from receiver.Decoder import Decoder
from receiver.DeScrambler import DeScrambler
from receiver.PolarizedDetector import PolarizedDetector
from utils.PolarizedMIMO import validate, channel_and_precoder, nominal_rate, MODEL_NOTE


def _data(values, sample_rate, padding=0):
    count = values.shape[-1]
    return dict(signal_stream=values, sample_rate_Hz=sample_rate, duration_seconds=count/sample_rate,
                signal_length=count, padding_bit_num=padding)


def _waveform(grid, nfft, cp):
    # grid uses centered physical frequencies; these IFFT/CP samples are display
    # products. Channel/detection operate on frequency grids, without synchronization.
    time = np.fft.ifft(np.fft.ifftshift(grid, axes=1), axis=1)
    if cp:
        time = np.concatenate((time[:, -cp:], time), axis=1)
    return time.transpose(2, 0, 3, 1).reshape(grid.shape[2], -1)


def run_polarized_link(params, progress_callback=None):
    if params.get("mimo_waveform_mode", False):
        return run_waveform_link(params, progress_callback)
    validate(params)
    ctx = FixedPointContext.from_params(params)
    if progress_callback:
        progress_callback(5)
    info = BitStreamProcessor(params).run()
    source = Scrambler(params).scramble(info) if params.get("scramble") else info
    encoded = Encoder(params).encode(source)
    modulated = THzModulator(params).modulate(encoded)
    streams = int(params.get("num_spatial_streams"))
    nfft, nsym, cp = int(params.get("subwave_num")), int(params.get("subframe_ofdm_num")), int(params.get("gi_length"))
    frames = int(info["frame_num"])
    logical = modulated["signal_stream"].reshape(frames, nsym, nfft, streams).transpose(0, 2, 3, 1)
    channel, precoder, spacing = channel_and_precoder(params)
    mid = "mimo.tx.polarized_precoder"
    operation = ctx.module_enabled(mid) and ctx.arithmetic_level(mid) == "operation"
    transmitted = (np.stack([ctx.matmul(precoder,frame.transpose(1,0,2).reshape(streams,-1),mid,role="output",a_role="coefficient",b_role="input").reshape(4,nfft,nsym).transpose(1,0,2) for frame in logical])
                   if operation else ctx.quantize(np.einsum("ij,fkjt->fkit", precoder, logical), mid))
    ctx.record_coverage(mid, "operation" if operation else "boundary" if ctx.module_enabled(mid) else "float", "unit-total-power 4-port precoding")
    if progress_callback:
        progress_callback(35)
    clean = np.einsum("kij,fkjt->fkit", channel, transmitted)
    noise_var = float(10.**(-float(params.get("SNRdB"))/10)) if params.get("enable_awgn", True) else 0.
    # Keep channel noise reproducible and independent of the payload generator
    # and of process-global random draws made by other GUI tasks.
    noise_rng = np.random.default_rng(np.random.SeedSequence(params.get("random_seed")).spawn(1)[0])
    noise = ((noise_rng.standard_normal(clean.shape)+1j*noise_rng.standard_normal(clean.shape))*np.sqrt(noise_var/2)
             if params.get("enable_awgn", True) else np.zeros_like(clean))
    if ctx.stimulus is not None and params.get("enable_awgn", True):
        if "noise" in ctx.stimulus:
            noise = ctx.stimulus["noise"]
            if noise.shape != clean.shape:
                raise ValueError("paired polarization noise shape mismatch")
            noise_var = ctx.stimulus["noise_power"]
        else:
            ctx.stimulus.update(noise=noise.copy(), noise_power=noise_var)
    received = ctx.quantize(clean+noise, "mimo.rx.frequency_samples")
    if progress_callback:
        progress_callback(55)
    detected, llr_grid, diagnostics = PolarizedDetector(params).detect(received, channel, precoder, noise_var)
    if progress_callback:
        progress_callback(90)
    recovered = detected.transpose(0, 3, 1, 2).reshape(-1)
    llrs = llr_grid.transpose(0, 2, 1, 3, 4).reshape(-1)
    soft = _data(llrs, encoded["sample_rate_Hz"], info["padding_bit_num"])
    soft.update(llr_input_kind="soft", input_is_soft=True)
    decoder = Decoder(params)
    decoded = decoder.decode(soft)
    if params.get("scramble"):
        decoded = DeScrambler(params).descramble(decoded)
    valid_bits = len(info["signal_stream"])-int(info["padding_bit_num"])
    from simulation.fixedpoint_comparison import bit_block_metrics, evm
    block = decoder.packet_size if params.get("code_type") == "LDPC" else int(info["frame_bit_num"])
    counts = bit_block_metrics(info["signal_stream"], decoded["signal_stream"], block, int(info["frame_bit_num"]), valid_bits)
    counts["evm"] = evm(modulated["signal_stream"], recovered)
    counts.update(receiver_failure=None, length_events=[], length_mismatch=bool(counts["length_mismatch"]))
    sample_rate = float(params.get("bandwidth"))
    tx_wave, rx_wave = _waveform(transmitted, nfft, cp), _waveform(received, nfft, cp)
    duration = tx_wave.shape[-1]/sample_rate
    raw_rate = valid_bits/duration
    nominal = nominal_rate(params)
    from utils.PolarizedMIMO import is_singlepol
    metadata = dict(simulation_domain="frequency_equivalent", mimo_scheme=params.get("mimo_scheme"),
                    model_assumptions=MODEL_NOTE, physical_ports=4, logical_streams=streams,
                    mimo_spacing_m=spacing, mimo_distance_m=float(params.get("mimo_distance_m")),
                    snr_reference="total_tx_energy_per_tone / per_rx_complex_noise_variance",
                    nominal_phy_rate_bps=nominal, detection_seconds=diagnostics["detection_seconds"],
                    synchronization_performed=False, csi_mode="ideal", noise_rng="SeedSequence(seed).spawn(1)[0]")
    metadata.update(spatial_positions=4 if is_singlepol(params) else 2, polarizations=1 if is_singlepol(params) else 2)
    if is_singlepol(params):
        metadata["model_assumptions"] = "频域参考：四空间位置单极化、中心 LOS 空间模态六流过载预编码、完美 CSI 与 AWGN；无同步开销。"
    if params.get("code_type") == "LDPC":
        metadata["mimo_ldpc_profile"] = "platform_standard"
    tx_signal = _data(tx_wave, sample_rate, info["padding_bit_num"])
    rx_signal = _data(rx_wave, sample_rate, info["padding_bit_num"])
    tx_signal.update(**metadata, num_tx=4, frequency_grid=transmitted)
    rx_signal.update(**metadata, noise_power=noise_var, frequency_grid=received,
                     mimo_channel_frequency_response=channel.transpose(1, 2, 0))
    equalized = _data(recovered, sample_rate, info["padding_bit_num"])
    equalized.update(detector_diagnostics=diagnostics, mimo_channel_nmse=0.,
                     channel_freq_response=channel.transpose(1, 2, 0), noise_var=noise_var,
                     simulation_domain="frequency_equivalent")
    result = dict(params=params, seed=params.get("random_seed"), tx_signal=tx_signal, rx_signal=rx_signal,
                  rx_data=decoded, rx_equalized=equalized, rx_matched=None, rx_downsampled=None,
                  rx_iq_compensated=None, rx_iq_frontend_compensated=None, tx_modulated=modulated,
                  rx_llr=soft, noise_var=noise_var, ber=counts["ber"], tx_bit_len=valid_bits,
                  raw_throughput_bps=raw_rate, effective_throughput_bps=raw_rate*(1-counts["ber"]),
                  spectral_efficiency_bps_per_hz=raw_rate*(1-counts["ber"])/sample_rate,
                  EbN0_dB=float(params.get("SNRdB"))-10*np.log10(nominal/sample_rate),
                  mimo_channel_nmse=0., mimo_mean_condition_number=diagnostics["mean_condition_number"],
                  information_bits=info["signal_stream"], valid_information_bits=valid_bits,
                  comparison_metrics=counts, **metadata)
    for node, value in (("tx.waveform", tx_wave), ("channel.output", rx_wave), ("rx.equalizer", recovered), ("rx.llr", llrs)):
        ctx.observe(node, value)
    if ctx.config.enable_fixed or ctx.range_enabled:
        result["fixed_point_report"] = ctx.report()
    if progress_callback:
        progress_callback(98)
    return result


def run_waveform_link(params, progress_callback=None):
    """Six logical streams through real IFFT/CP, RF channel and training sync."""
    from types import SimpleNamespace
    from transmitter.MIMOOFDMProcessor import MIMOOFDMProcessor
    from channel.THzChannel import THzChannel
    from receiver.MIMOReceiverProcessor import MIMOReceiverProcessor
    from simulation.fixedpoint_comparison import bit_block_metrics, evm
    from utils.PolarizedMIMO import is_singlepol
    validate(params)
    ctx = FixedPointContext.from_params(params)
    def progress(value):
        if progress_callback:
            progress_callback(value)
    progress(5)
    info = BitStreamProcessor(params).run()
    source = Scrambler(params).scramble(info) if params.get("scramble") else info
    encoded = Encoder(params).encode(source)
    modulated = THzModulator(params).modulate(encoded)
    tx = MIMOOFDMProcessor(params).process(modulated)
    progress(35)
    rx = THzChannel(params).run(tx)
    progress(55)
    front = MIMOReceiverProcessor(params, SimpleNamespace(tx_signal_dict=tx))
    equalized = front.process(rx)
    soft = _data(equalized["joint_llrs"], encoded["sample_rate_Hz"], info["padding_bit_num"])
    soft.update(llr_input_kind="soft", input_is_soft=True)
    progress(90)
    decoded = Decoder(params).decode(soft)
    if params.get("scramble"):
        decoded = DeScrambler(params).descramble(decoded)
    valid = len(info["signal_stream"])-info["padding_bit_num"]
    counts = bit_block_metrics(info["signal_stream"], decoded["signal_stream"], 1344, int(info["frame_bit_num"]), valid)
    counts.update(receiver_failure=None, length_events=[])
    counts["evm"] = evm(modulated["signal_stream"], equalized["signal_stream"])
    raw = valid/tx["duration_seconds"]
    nominal = nominal_rate(params)
    result = dict(params=params, seed=params.get("random_seed"), tx_signal=tx, rx_signal=rx,
                  rx_data=decoded, rx_equalized=equalized, rx_matched=front.compensated_signal,
                  rx_modulated=None, tx_modulated=modulated, rx_llr=soft,
                  information_bits=info["signal_stream"], valid_information_bits=valid,
                  comparison_metrics=counts, ber=counts["ber"], tx_bit_len=valid,
                  noise_var=equalized["noise_var"], raw_throughput_bps=raw,
                  effective_throughput_bps=raw*(1-counts["ber"]),
                  spectral_efficiency_bps_per_hz=raw*(1-counts["ber"])/float(params.get("bandwidth")),
                  EbN0_dB=float(params.get("SNRdB"))-10*np.log10(nominal/float(params.get("bandwidth"))),
                  nominal_phy_rate_bps=nominal, synchronization_performed=True,
                  simulation_domain="time_domain", mimo_scheme=params.get("mimo_scheme"),
                  physical_ports=4, logical_streams=6, csi_mode=params.get("mimo_csi_mode"),
                  mimo_ldpc_profile="platform_standard", mimo_channel_nmse=equalized["mimo_channel_nmse"],
                  mimo_mean_condition_number=float(np.mean(np.linalg.cond(rx["mimo_channel_frequency_response"].transpose(2,0,1)))),
                  detection_seconds=equalized["detector_diagnostics"]["detection_seconds"],
                  spatial_positions=4 if is_singlepol(params) else 2,
                  polarizations=1 if is_singlepol(params) else 2,
                  model_assumptions=("时域 OFDM：同步、CFO、训练 LS、六流过载软检测；四个单极化空间位置、中心 LOS 空间模态预编码、单位酉接收变换与可选公共多径。" if is_singlepol(params) else
                                     "时域 OFDM：重复同步、CFO 补偿、正交训练 LS、六流联合软检测；理想 H/V 隔离，中心频率几何 LOS 与可选多径。"),
                  snr_reference="received_waveform_power / per_port_time_noise_variance")
    if ctx.config.enable_fixed or ctx.range_enabled:
        result["fixed_point_report"] = ctx.report()
    progress(98)
    return result


def run_batch_point(params, snr, max_frames, min_runs, min_errors, progress_callback=None):
    """Use the same platform entry point and distinct seeds in batch comparisons."""
    from simulation.SimulationManager import SimulationManager
    params.validate()
    manager = SimulationManager(params, save_plots=False)
    base_seed = int(params.get("random_seed") or 2026)
    bits = errors = runs = 0
    duration = 0.
    while runs < max_frames and (runs < min_runs or errors < min_errors):
        output = manager.run_once(dict(SNRdB=snr, random_seed=base_seed+runs, seed_strategy="固定种子"))["result"]
        counts = output["comparison_metrics"]
        bits += counts["bits"]
        errors += counts["bit_errors"]
        duration += output["tx_signal"]["duration_seconds"]
        runs += 1
        if progress_callback:
            progress_callback(runs, errors)
    raw = bits/duration if duration else 0.
    ber = errors/bits if bits else float("nan")
    nominal = nominal_rate(params)
    return dict(SNRdB=snr, BER=ber, total_bits=bits, total_errors=errors, total_frames=runs,
                raw_throughput_bps=raw, actual_rate_bps=raw, effective_throughput_bps=raw*(1-ber),
                spectral_efficiency_bps_per_hz=raw/float(params.get("bandwidth")),
                EbN0_dB=snr-10*np.log10(nominal/float(params.get("bandwidth"))),
                simulation_domain=output["simulation_domain"], model_assumptions=output["model_assumptions"],
                mimo_scheme=params.get("mimo_scheme"), nominal_phy_rate_bps=nominal,
                mimo_ldpc_profile="platform_standard" if params.get("code_type") == "LDPC" else None,
                logical_streams=int(params.get("num_spatial_streams")), physical_ports=4,
                spatial_positions=output.get("spatial_positions", 2), polarizations=output.get("polarizations", 2))
