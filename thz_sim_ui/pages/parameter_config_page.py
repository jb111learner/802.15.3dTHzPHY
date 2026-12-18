from __future__ import annotations

import ast
from copy import deepcopy

from PySide6.QtWidgets import (
    QFileDialog, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from thz_sim_ui.widgets.charts import TextSummaryCard
from thz_sim_ui.widgets.common import PlaceholderList, TwoColumnMetricGrid
from thz_sim_ui.widgets.forms import combo, dspin, line, make_form_group, spin
from thz_sim_ui.widgets.workbench import WorkbenchPage
from utils.PolarizedMIMO import SCHEMES, UI_SCHEMES, LEGACY_SCHEME, LEGACY_LABEL, MODEL_NOTE, preset, scheme_from_ui

# ── P01–P12 参数测试模版 ──────────────────────────────────────────
PRESET_TABLE = {
    "P01 — SC + QPSK + RS + AWGN":       {"链路模式": "SC", "调制": "QPSK",  "编码": "RS（192,255）",     "信道": "AWGN"},
    "P02 — SC + QPSK + LDPC + AWGN":     {"链路模式": "SC", "调制": "QPSK",  "编码": "LDPC（1344,1440）", "信道": "AWGN"},
    "P03 — SC + 16QAM + RS + AWGN":      {"链路模式": "SC", "调制": "16QAM", "编码": "RS（192,255）",     "信道": "AWGN"},
    "P04 — SC + 16QAM + LDPC + AWGN":    {"链路模式": "SC", "调制": "16QAM", "编码": "LDPC（1344,1440）", "信道": "AWGN"},
    "P05 — SC + 64QAM + RS + AWGN":      {"链路模式": "SC", "调制": "64QAM", "编码": "RS（192,255）",     "信道": "AWGN"},
    "P06 — SC + 64QAM + LDPC + AWGN":    {"链路模式": "SC", "调制": "64QAM", "编码": "LDPC（1344,1440）", "信道": "AWGN"},
    "P07 — OFDM + QPSK + RS + AWGN":     {"链路模式": "SISO-OFDM", "调制": "QPSK",  "编码": "RS（11,15）",      "信道": "AWGN"},
    "P08 — OFDM + QPSK + LDPC + AWGN":   {"链路模式": "SISO-OFDM", "调制": "QPSK",  "编码": "LDPC（1344,1440）", "信道": "AWGN"},
    "P09 — OFDM + 16QAM + RS + AWGN":    {"链路模式": "SISO-OFDM", "调制": "16QAM", "编码": "RS（11,15）",      "信道": "AWGN"},
    "P10 — OFDM + 16QAM + LDPC + AWGN":  {"链路模式": "SISO-OFDM", "调制": "16QAM", "编码": "LDPC（1344,1440）", "信道": "AWGN"},
    "P11 — OFDM + 64QAM + RS + AWGN":    {"链路模式": "SISO-OFDM", "调制": "64QAM", "编码": "RS（11,15）",      "信道": "AWGN"},
    "P12 — OFDM + 64QAM + LDPC + AWGN":  {"链路模式": "SISO-OFDM", "调制": "64QAM", "编码": "LDPC（1344,1440）", "信道": "AWGN"},
}
for index, (scheme, label) in enumerate(UI_SCHEMES.items(), 13):
    PRESET_TABLE[f"P{index:02d} — {label}"] = {"链路模式": "MIMO-OFDM", "调制": "256QAM",
        "编码": "LDPC（1344,1440）" if scheme.endswith("soft_ldpc") else "无编码", "MIMO方案": scheme, "信道": "LOS+AWGN"}
PRESET_KEYS = list(PRESET_TABLE.keys())

# ── 调制阶数映射 ──────────────────────────────────────────────────
MOD_ORDER = {"BPSK": 1, "QPSK": 2, "8PSK": 3, "16QAM": 4, "64QAM": 6, "256QAM": 8}

# ── 编码效率映射 ──────────────────────────────────────────────────
CODE_RATE = {
    "RS（192,255）":     (192, 255),
    "RS（11,15）":       (11, 15),
    "LDPC（1344,1440）": (1344, 1440),
    "LDPC（1056,1440）": (1056, 1440),
    "无编码":             (1, 1),
}

# ── 前导码长度 (SYNC + SFD + CES) ─────────────────────────────────
# Short: SYNC=14×128=1792, SFD=128, CES=b128(128)+a512(512)+b512(512)+a256(256)=1408
# Long:  SYNC=28×128=3584, SFD=128, CES=1408
PREAMBLE_LEN = {"短前导": 1792 + 128 + 1408, "长前导": 3584 + 128 + 1408}  # 3328 / 5120


class ParameterConfigPage(WorkbenchPage):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("参数配置", "链路参数工作台，右侧实时刷新摘要、速率、校验和帧结构。", parent)

        # =================================================================
        # 工程参数
        # =================================================================
        self.project_name = line("")
        self.preset_mode = combo(PRESET_KEYS)
        self.preset_mode.currentIndexChanged.connect(self._on_preset_changed)
        self.link_name = line("THz_Link_Main")

        # =================================================================
        # 链路参数
        # =================================================================
        self.link_mode = combo(["SC", "SISO-OFDM", "MIMO-OFDM"])
        self.mimo_scheme = combo(list(UI_SCHEMES.values()))
        self.mimo_tx_ports = spin(1, 8, 2)
        self.mimo_rx_ports = spin(1, 8, 2)
        self.mimo_streams = spin(1, 12, 2)
        self.mimo_distance = dspin(.01, 10000, 10., suffix=" m")
        self.mimo_spacing = dspin(0, 10, 0., decimals=6, suffix=" m")
        self.mimo_spacing.setToolTip("0 表示按 sqrt(波长×距离/2) 自动配置间距")
        self.mimo_model_note = QLabel()
        self.mimo_model_note.setWordWrap(True)
        self._mimo_extra = {}
        self.bandwidth = dspin(1, 200, 30, suffix="GHz")
        self.fc = dspin(0.1, 10000, 1000, suffix="GHz")

        self.bit_source = combo(["PRBS", "文件输入"])
        self.bit_source.currentIndexChanged.connect(self._on_bit_source_changed)
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setPlaceholderText("选择数据文件...")
        self.file_path_edit.setEnabled(False)
        self.file_path_btn = QPushButton("浏览")
        self.file_path_btn.setToolTip("选择数据文件；选择成功后将自动切换为“文件输入”")
        self.file_path_btn.clicked.connect(self._on_browse_file)
        file_row = QHBoxLayout()
        file_row.addWidget(self.file_path_edit)
        file_row.addWidget(self.file_path_btn)
        self.file_path_widget = QWidget()
        self.file_path_widget.setLayout(file_row)

        self.subframe_length = spin(1, 2000, 480, "symbols")
        self.subframe_num = spin(1, 100, 51)
        self.cp_length = spin(0, 512, 32, "symbols")

        self.modulation = combo(["QPSK", "16QAM", "64QAM", "256QAM"])
        self.coding = combo(list(CODE_RATE.keys()))
        self.scrambling = combo(["启用", "关闭"])

        self.rs_decode_mode = combo(["硬译码", "Chase软译码"])
        self.rs_decode_mode.currentIndexChanged.connect(self._on_rs_decode_changed)
        self.chase_num = spin(1, 10, 3)
        self.chase_num.setEnabled(False)

        self.preamble = combo(["短前导", "长前导"])

        self.ofdm_subcarriers = combo(["64", "128", "256", "512", "1024"])
        self.ofdm_subcarriers.setCurrentIndex(3)
        self.ofdm_symbols = spin(1, 100, 48)
        self.pilot_indexes = line("[0, 16, 32]")

        self.pulse_shaping = combo(["rc", "rrc", "rect"])
        self.pulse_shaping.setCurrentText("rrc")
        self.rolloff_factor = dspin(0, 1, 0.22)
        self.rolloff_factor.setSingleStep(0.01)
        self.filter_span = spin(1, 128, 32, "samples")
        self.oversampling_factor = combo(["1x", "2x", "4x", "8x"])
        self.oversampling_factor.setCurrentText("4x")

        self.sample_rate = dspin(1, 3000000, 30000, suffix="MBd")
        self.sample_rate.setSingleStep(1000)
        self.duration = dspin(0.01, 1000, 0.01, suffix="ms")
        self.duration.setSingleStep(0.01)

        # 接收端补偿开关
        self.enable_cfo_comp = combo(["是", "否"])
        self.enable_cfo_comp.setCurrentText("否")
        self.enable_iq_comp = combo(["是", "否"])
        self.enable_iq_comp.setCurrentText("否")
        self.enable_ch_est = combo(["是", "否"])
        self.enable_ch_est.setCurrentText("是")

        self.seed_strategy = combo(["固定种子", "递增种子", "时间种子"])
        self.numeric_mode = combo(["浮点", "量化仿真", "定点"])
        self.numeric_mode_note = QLabel()
        self.numeric_mode_note.setWordWrap(True)
        self.fixed_word_length = spin(2, 62, 16)
        self.fixed_fractional_length = spin(0, 61, 12)
        self.fixed_rounding = combo(["nearest_even", "nearest_away", "toward_zero", "floor", "ceil"])
        self.fixed_saturation = combo(["启用", "关闭"])
        self.range_statistics = combo(["关闭", "启用"])
        self._fixed_extra = {}
        self.fixed_word_length.valueChanged.connect(
            lambda value: self.fixed_fractional_length.setMaximum(value - 1)
        )
        self.fixed_fractional_length.setMaximum(15)

        # =================================================================
        # 左侧表单
        # =================================================================
        self.add_left_widget(
            make_form_group("工程参数", [
                ("工程名称", self.project_name),
                ("参数测试模版", self.preset_mode),
                ("链路名称", self.link_name),
            ])
        )

        self.add_left_widget(
            make_form_group("链路参数", [
                ("链路模式", self.link_mode),
                ("带宽", self.bandwidth),
                ("载频", self.fc),
                ("数据源配置", self.bit_source),
                ("文件地址", self.file_path_widget),
                ("数据子帧长度", self.subframe_length),
                ("单帧数据子帧数量", self.subframe_num),
                ("CP长度", self.cp_length),
                ("调制方式", self.modulation),
                ("信道编码类型", self.coding),
                ("RS译码方式", self.rs_decode_mode),
                ("Chase译码试探数", self.chase_num),
                ("扰码配置", self.scrambling),
                ("前导码配置", self.preamble),
                ("OFDM子载波数", self.ofdm_subcarriers),
                ("单帧OFDM符号数", self.ofdm_symbols),
                ("块状导频索引", self.pilot_indexes),
                ("波形成形", self.pulse_shaping),
                ("滚降因子", self.rolloff_factor),
                ("滤波器跨度", self.filter_span),
                ("过采样率", self.oversampling_factor),
                ("采样率", self.sample_rate),
                ("时长", self.duration),
                ("频偏补偿", self.enable_cfo_comp),
                ("IQ补偿", self.enable_iq_comp),
                ("信道估计与均衡", self.enable_ch_est),
            ])
        )

        self._mimo_group = make_form_group("MIMO 传输方案", [("传输方案", self.mimo_scheme)])
        for internal in (self.mimo_tx_ports, self.mimo_rx_ports, self.mimo_streams,
                         self.mimo_distance, self.mimo_spacing, self.mimo_model_note):
            internal.hide()
        self.add_left_widget(self._mimo_group)
        self.mimo_scheme.currentTextChanged.connect(self._on_mimo_scheme_changed)
        self.link_mode.currentTextChanged.connect(self._on_mimo_link_changed)
        self.add_left_widget(
            make_form_group("任务运行参数", [
                ("随机种子策略", self.seed_strategy),
            ])
        )
        numeric_group = make_form_group("数值精度", [
            ("仿真数值模式", self.numeric_mode),
            ("模式说明", self.numeric_mode_note),
            ("定点字长", self.fixed_word_length),
            ("定点小数位", self.fixed_fractional_length),
            ("舍入规则", self.fixed_rounding),
            ("溢出饱和", self.fixed_saturation),
            ("范围统计", self.range_statistics),
        ])
        self._numeric_form = numeric_group.layout()
        self.add_left_widget(numeric_group)
        self.numeric_mode.currentTextChanged.connect(self._update_fixed_visibility)

        # =================================================================
        # 右侧 — 四大信息区块
        # =================================================================
        self._ov_container = QWidget()
        self._ov_layout = QGridLayout(self._ov_container)
        self._ov_layout.setContentsMargins(8, 8, 8, 8)
        self._ov_layout.setSpacing(8)

        self._rate_container = QWidget()
        self._rate_layout = QGridLayout(self._rate_container)
        self._rate_layout.setContentsMargins(8, 8, 8, 8)
        self._rate_layout.setSpacing(8)

        self._val_table = QTableWidget(8, 4)
        self._val_table.setHorizontalHeaderLabels(["级别", "参数", "说明", "建议"])
        self._val_table.verticalHeader().setVisible(False)

        self._fs_table = QTableWidget(8, 2)
        self._fs_table.setHorizontalHeaderLabels(["项目", "符号数"])
        self._fs_table.verticalHeader().setVisible(False)

        right_root = QVBoxLayout()
        right_root.setContentsMargins(0, 0, 0, 0)
        right_root.setSpacing(10)

        right_root.addWidget(self._build_overview_block())
        right_root.addWidget(self._build_rate_block())
        right_root.addWidget(self._build_validation_block())
        right_root.addWidget(self._build_frame_structure_block())
        right_root.addStretch()

        container = QWidget()
        container.setLayout(right_root)
        self.add_right_widget(container)

        # ── 信号连接：参数变更 → 延迟刷新（不阻塞 UI）──
        self._refresh_pending = False
        self._refresh_guard = False
        for w in self._refresh_sources():
            if hasattr(w, "currentIndexChanged"):
                w.currentIndexChanged.connect(self._schedule_refresh)
            elif hasattr(w, "valueChanged"):
                w.valueChanged.connect(self._schedule_refresh)
            elif hasattr(w, "textChanged"):
                w.textChanged.connect(self._schedule_refresh)
        self._refresh_all()

    # =================================================================
    # 右侧区块构建
    # =================================================================
    def _build_overview_block(self) -> QWidget:
        return self._ov_container

    def _build_rate_block(self) -> QWidget:
        return self._rate_container

    def _build_validation_block(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        title = QLabel("参数校验提示")
        title.setStyleSheet("font-weight: bold; font-size: 13px;")
        layout.addWidget(title)
        layout.addWidget(self._val_table)
        return panel

    def _build_frame_structure_block(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        title = QLabel("帧结构总览")
        title.setStyleSheet("font-weight: bold; font-size: 13px;")
        layout.addWidget(title)
        layout.addWidget(self._fs_table)
        return panel

    # =================================================================
    # 刷新核心（轻量 QLabel/QTable 文本更新，不影响仿真）
    # =================================================================
    def _schedule_refresh(self, *_args) -> None:
        """合并短时间内的多次变更，只执行一次刷新"""
        if self._refresh_pending:
            return
        self._refresh_pending = True
        from PySide6.QtCore import QTimer
        QTimer.singleShot(20, self._do_refresh)

    def _do_refresh(self) -> None:
        self._refresh_pending = False
        if self._refresh_guard:
            return
        self._refresh_guard = True
        try:
            self._update_mimo_state()
            p = self._collect_params()
            self._refresh_overview(p)
            self._refresh_rate(p)
            self._refresh_validation(p)
            self._refresh_frame_structure(p)
        finally:
            self._refresh_guard = False

    def _refresh_all(self) -> None:
        """立即刷新（初始化时调用）"""
        self._update_fixed_visibility()
        self._update_mimo_state()
        self._refresh_guard = True
        try:
            p = self._collect_params()
            self._refresh_overview(p)
            self._refresh_rate(p)
            self._refresh_validation(p)
            self._refresh_frame_structure(p)
        finally:
            self._refresh_guard = False

    def _update_fixed_visibility(self) -> None:
        mode = self.numeric_mode.currentText()
        is_fixed = mode != "浮点"
        for editor in (self.fixed_word_length, self.fixed_fractional_length,
                       self.fixed_rounding, self.fixed_saturation):
            self._numeric_form.setRowVisible(editor, is_fixed)
        self.numeric_mode_note.setText({
            "浮点": "使用原浮点链路。",
            "量化仿真": "模块边界量化，内部使用浮点运算。",
            "定点": "按链路启用已支持模块的整数内核（变换、滤波、同步或估计/均衡）。"
                    "包含整数星座映射、软解调和 LDPC Min-Sum 迭代；物理信道默认浮点。"
                    "SC 自适应 IQ 等尚未支持的模块仍按覆盖报告标注。"
                    "SISO-OFDM 支持整数 IQ 联合补偿和相位跟踪；不支持的整数配置会报错。",
        }[mode])
        if self.link_mode.currentText() == "MIMO-OFDM" and self._scheme_id() in SCHEMES:
            self.numeric_mode_note.setText({"浮点": "MIMO 时域链路使用浮点运算。",
                "量化仿真": "对星座、预编码、频域接收量和 LLR 等节点做边界量化。",
                "定点": "使用整数预编码、同步、FFT、信道估计、频偏补偿、联合软检测和 LDPC。几何与模态系数预先生成，覆盖报告标注实际运算范围。"}[mode])

    def _scheme_id(self):
        return scheme_from_ui({"MIMO传输方案": self.mimo_scheme.currentText()})

    def _on_mimo_link_changed(self, text):
        if text == "MIMO-OFDM" and self._scheme_id() in SCHEMES:
            self._on_mimo_scheme_changed()

    def _on_mimo_scheme_changed(self, *_args):
        scheme = self._scheme_id()
        if scheme not in SCHEMES:
            ports = 2
            self.mimo_tx_ports.setValue(ports)
            self.mimo_rx_ports.setValue(ports)
            self.mimo_streams.setValue(ports)
            self._update_mimo_state()
            self._schedule_refresh()
            return
        cfg = preset(scheme)
        values = self.get_all_parameters()
        values.update({"链路模式": "MIMO-OFDM", "MIMO传输方案": UI_SCHEMES[scheme],
            "MIMO发射端口数": 4, "MIMO接收端口数": 4, "MIMO逻辑流数": cfg["num_spatial_streams"],
            "带宽": 30., "载频": 1000., "采样率": 30000., "OFDM子载波数": "1024",
            "CP长度": 32, "单帧OFDM符号数": 45, "块状导频索引": "[]", "过采样率": "1x",
            "调制方式": "256QAM", "信道编码类型": "LDPC（1344,1440）" if scheme.endswith("soft_ldpc") else "无编码",
            "信道估计与均衡": "是",
            "_mimo_params": {k: cfg[k] for k in ("ldpc_max_iter", "ldpc_decode_algorithm", "ldpc_min_sum_alpha", "ldpc_llr_clip")}})
        self.set_all_parameters(values)

    def _update_mimo_state(self):
        mimo = self.link_mode.currentText() == "MIMO-OFDM"
        polarized = mimo and self._scheme_id() in SCHEMES
        self._mimo_group.setVisible(mimo)
        for editor in (self.mimo_tx_ports, self.mimo_rx_ports, self.mimo_streams):
            editor.setEnabled(mimo and not polarized)
        for editor in (self.mimo_distance, self.mimo_spacing):
            editor.setEnabled(polarized)
        for editor in (self.modulation, self.coding, self.oversampling_factor, self.pilot_indexes,
                       self.sample_rate):
            editor.setEnabled(not polarized)
        if polarized:
            if self.sample_rate.value() != self.bandwidth.value()*1000:
                self.sample_rate.setValue(self.bandwidth.value()*1000)
        self.mimo_model_note.clear()

    def _collect_params(self) -> dict:
        """收集所有当前参数值"""
        mode_str = self.link_mode.currentText()   # SC / SISO-OFDM / MIMO-OFDM
        is_ofdm = mode_str != "SC"
        is_mimo = mode_str == "MIMO-OFDM"
        polarized = is_mimo and self._scheme_id() in SCHEMES
        n_streams = self.mimo_streams.value() if is_mimo else 1
        mod_str = self.modulation.currentText()
        code_str = self.coding.currentText()
        nbps = MOD_ORDER.get(mod_str, 1)
        k, n = CODE_RATE.get(code_str, (1, 1))
        eta_c = k / n

        # 帧结构
        preamble_len = PREAMBLE_LEN.get(self.preamble.currentText(), 5120)
        cp_len = self.cp_length.value()

        if is_ofdm:
            n_sc = int(self.ofdm_subcarriers.currentText())
            n_sym = self.ofdm_symbols.value()
            try:
                pilots = ast.literal_eval(self.pilot_indexes.text())
                n_pilots = len(pilots) if isinstance(pilots, list) else 0
            except (ValueError, SyntaxError):
                n_pilots = 0
            n_data_sym = n_sym - n_pilots
            n_data = n_data_sym * n_sc
        else:
            n_sc = self.subframe_length.value()  # SC 块大小
            n_sym = self.subframe_num.value()
            n_data = n_sc * n_sym
            n_pilots = 0

        rs = self.sample_rate.value() * 1e6  # MBd → Bd

        # frame_bit_num (对齐 DataProcesser.frame_process 的校验逻辑)
        if is_ofdm:
            frame_bits_raw = nbps * n_data_sym * n_sc * eta_c * (n_streams if polarized else 1)
        else:
            frame_bits_raw = nbps * n_sc * n_sym * eta_c
        frame_bit_num = round(frame_bits_raw)
        need_pad = abs(frame_bits_raw - frame_bit_num) > 1e-9

        # 补零计算 (参考 DataProcesser.frame_process)
        total_bits = int(rs * nbps * self.duration.value() * 1e-3)  # Rs(MBd) × Nb × dur(ms)
        pad_bits = 0 if not need_pad else (frame_bit_num - (total_bits % frame_bit_num)) % frame_bit_num
        if polarized and frame_bit_num > 0:
            pad_bits = (-total_bits) % frame_bit_num
        total_frames = (
            (total_bits + pad_bits) // frame_bit_num if frame_bit_num > 0 else 0
        )

        # ── 帧结构 / 帧效率 ──
        if polarized:
            n_data *= n_streams
            n_frame = (n_sym+6)*(n_sc+cp_len)+32
            eta_f = n_sym*n_sc/n_frame
        elif is_mimo:
            # MIMO 帧结构（与发射端逐帧组帧一致）：
            #   每帧 = 保护间隔 64 + (2 SYNC + 2 训练 + 每流数据块) × (n_sc+cp)
            #   数据块数 = ceil(n_data_sym / 2)（每流 n_data_sym×n_sc/2 符号）
            # 帧效率按单流时间线计算（帧长为时间量纲，n_data 为两流符号总数，
            # 取单流符号数 n_data/2），保证 ηf ≤ 1、R ≤ R0。
            import math as _math
            blocks_per_stream = _math.ceil(n_data_sym / n_streams)
            n_frame = 64 + (2 + self.mimo_tx_ports.value() + blocks_per_stream) * (n_sc + cp_len)
            eta_f = (n_data / n_streams) / n_frame if n_frame > 0 else 0.0
        elif is_ofdm:
            n_frame = preamble_len + (n_sc + cp_len) * n_sym
            eta_f = n_data / n_frame
        else:
            n_frame = preamble_len + (n_sc + cp_len) * n_sym
            eta_f = n_data / n_frame
        eta = eta_c * eta_f

        # ── 理论谱效 ──
        if is_ofdm:
            eta_cp = n_sc / (n_sc + cp_len) if (n_sc + cp_len) > 0 else 0.0
            # MIMO 不用块状导频（训练符号已计入帧效率 ηf），ηpilot=1
            eta_pilot = 1.0 if is_mimo else ((n_sym - n_pilots) / n_sym if n_sym > 0 else 0.0)
        else:
            eta_cp = n_sc / (n_sc + cp_len) if (n_sc + cp_len) > 0 else 0.0
            eta_pilot = 1.0
        # MIMO 双流使谱效翻倍
        eta_se_theory = eta_c * nbps * eta_cp * eta_pilot * n_streams
        if polarized:
            eta_se_theory = eta_c * nbps * eta_f * n_streams

        return {
            "is_ofdm": is_ofdm, "is_mimo": is_mimo, "n_streams": n_streams, "polarized": polarized,
            "mod_str": mod_str, "code_str": code_str,
            "nbps": nbps, "K": k, "N": n, "eta_c": eta_c,
            "preamble_len": preamble_len, "cp_len": cp_len,
            "n_sc": n_sc, "n_sym": n_sym, "n_data": n_data,
            "n_frame": n_frame, "n_pilots": n_pilots,
            "eta_f": eta_f, "eta": eta, "rs": rs,
            "eta_cp": eta_cp, "eta_pilot": eta_pilot,
            "eta_se_theory": eta_se_theory,
            "bandwidth": self.bandwidth.value(), "fc": self.fc.value(),
            "link_mode": self.link_mode.currentText(),
            "modulation": self.modulation.currentText(),
            "coding": self.coding.currentText(),
            "preamble": self.preamble.currentText(),
            "scrambling": self.scrambling.currentText(),
            "ofdm_subcarriers": self.ofdm_subcarriers.currentText(),
            "frame_bits_raw": frame_bits_raw, "frame_bit_num": frame_bit_num,
            "need_pad": need_pad, "total_bits": total_bits, "pad_bits": pad_bits,
            "total_frames": total_frames,
        }

    # ── 参数总览 ──
    def _refresh_overview(self, p: dict) -> None:
        # 清空重建
        while self._ov_layout.count():
            item = self._ov_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        R0 = p["rs"] * p["nbps"] * p["n_streams"]
        R = R0 * p["eta"]

        metrics = TwoColumnMetricGrid([
            ("理论速率", f"{R / 1e9:.2f} Gbps"),
            ("实际速率", "运行仿真后测量"),
            ("带宽设置", f"{p['bandwidth']:.1f} GHz"),
            ("理论谱效", f"{p['eta_se_theory']:.2f} bit/s/Hz"),
        ])
        mimo_note = f"（{p['n_streams']} 流）" if p["is_mimo"] else ""
        summary = PlaceholderList("当前配置摘要", [
            p["link_mode"] + mimo_note, p["modulation"], p["coding"],
            f"前导: {p['preamble']}", f"扰码: {p['scrambling']}",
        ])
        notes = TextSummaryCard("当前链路说明", [
            f"调制阶数 {p['nbps']} bits/sym，编码效率 {p['eta_c']:.3f}"
            + (f"，空间流数 {p['n_streams']}" if p["is_mimo"] else ""),
            f"帧效率 {p['eta_f']:.3f}，综合效率 {p['eta']:.3f}",
            f"符号速率 {p['rs']/1e6:.0f} MBd，R₀ = {R0/1e9:.2f} Gbps",
        ])
        self._ov_layout.addWidget(metrics, 0, 0, 1, 2)
        self._ov_layout.addWidget(summary, 1, 0)
        self._ov_layout.addWidget(notes, 1, 1)

    # ── 理论速率计算 ──
    def _refresh_rate(self, p: dict) -> None:
        while self._rate_layout.count():
            item = self._rate_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        R0 = p["rs"] * p["nbps"] * p["n_streams"]
        R = R0 * p["eta"]
        peak_card = TextSummaryCard("理论速率计算参数", [
            f"Rs = {p['rs']/1e6:.0f} MBd",
            f"log₂M = {p['nbps']} bits/sym",
            f"空间流数 = {p['n_streams']}" if p["is_mimo"] else "空间流数 = 1",
            f"调制层速率 = {R0/1e9:.2f} Gbps",
        ])
        net_card = TextSummaryCard("理论速率 R", [
            f"前导码: {p['preamble']} → {p['preamble_len']} symbols" if not p["is_mimo"] else
            f"时域六流链路：同步、训练、数据与 CP" if p["polarized"] else
            f"帧结构: 保护 + 2 SYNC + {self.mimo_tx_ports.value()} 训练 + 数据块 ×{p['n_streams']} 流",
            f"编码效率 ηc = {p['eta_c']:.4f}",
            f"帧效率 ηf = {p['eta_f']:.4f}"
            + ("（含同步、训练与 CP 开销）" if p["polarized"] else "（单流时间线，含逐帧 SYNC/训练开销）" if p["is_mimo"] else ""),
            f"综合效率 η = {p['eta']:.4f}",
            f"R = {R/1e9:.2f} Gbps",
        ])
        self._rate_layout.addWidget(peak_card, 0, 0)
        self._rate_layout.addWidget(net_card, 0, 1)

        se_card = TextSummaryCard("理论谱效 η_SE", [
            f"CP/GI效率 ηcp = {p['eta_cp']:.4f}",
            f"导频效率 ηpilot = {p['eta_pilot']:.4f}",
            f"编码效率 ηc = {p['eta_c']:.4f}",
            f"调制阶数 log₂M = {p['nbps']} bits/sym",
            f"逻辑流数 = {p['n_streams']}" if p["is_mimo"] else "空间流数 = 1",
            f"η_SE = ηc × log₂M × ηcp × ηpilot × 流数 = {p['eta_se_theory']:.4f} bit/s/Hz",
        ])
        self._rate_layout.addWidget(se_card, 1, 0, 1, 2)

    # ── 参数校验 ──
    def _refresh_validation(self, p: dict) -> None:
        rows = []
        if p["is_mimo"] and not p["polarized"]:
            valid_streams = p["n_streams"] == self.mimo_tx_ports.value() and p["n_streams"] <= self.mimo_rx_ports.value()
            rows.append(("通过" if valid_streams else "错误", "MIMO 端口与流数",
                         f"{self.mimo_tx_ports.value()} 发射 / {self.mimo_rx_ports.value()} 接收 / {p['n_streams']} 流",
                         "原有空间复用要求流数等于发射端口数且不超过接收端口数"))
        if p["polarized"] and "LDPC" in p["code_str"]:
            coded_bits = p["n_sc"]*p["n_sym"]*p["n_streams"]*p["nbps"]
            if coded_bits % 1440:
                rows.append(("错误", "LDPC 码块对齐", f"每帧 {coded_bits} 编码比特不能被 1440 整除",
                             "建议 OFDM 符号数取 15 的倍数"))
            else:
                rows.append(("通过", "LDPC 码块对齐", f"每帧 {coded_bits//1440} 个完整码块", "LDPC(1440,1344)"))
        # ① 帧比特数整数校验 (对齐 DataProcesser.frame_process)
        if p["need_pad"]:
            rows.append(("错误", "帧比特数",
                         f"frame_bit_num = {p['frame_bits_raw']:.3f} 非整数",
                         "调整子帧数/OFDM符号数使 frame_bit_num 为整数"))
        else:
            rows.append(("通过", "帧比特数",
                         f"frame_bit_num = {p['frame_bit_num']}",
                         "单帧比特数为整数，可正常组帧"))

        # ② 补零校验
        if p["pad_bits"] > 0:
            rows.append(("提示", "补零",
                         f"总比特 {p['total_bits']}，需补零 {p['pad_bits']} bits "
                         f"(占 {100*p['pad_bits']/max(p['total_bits']+p['pad_bits'],1):.1f}%)",
                         "增大时长或调整帧结构可减少补零比例"))
        else:
            rows.append(("通过", "帧对齐",
                         f"总比特 {p['total_bits']} 恰好对齐帧边界，无需补零",
                         ""))

        # ③ 帧数
        total_frames = (p["total_bits"] + p["pad_bits"]) // max(p["frame_bit_num"], 1)
        rows.append(("通过", "帧数",
                     f"约 {total_frames} 帧 ({p['total_bits']+p['pad_bits']} bits)",
                     f"每帧 {p['frame_bit_num']} bits"))

        # ④ CP 校验
        rows.append(("通过", "CP长度", f"CP = {p['cp_len']} symbols",
                     "用于吸收多径时延" if p["cp_len"] > 0 else "无保护间隔"))

        # ⑤ OFDM 导频校验
        if p["polarized"]:
            rows.append(("提示", "MIMO 帧结构", "重复同步、四端口正交训练与六流数据", "同步、训练与 CP 计入速率"))
        elif p["is_ofdm"] and p["is_mimo"]:
            rows.append(("提示", "导频索引",
                         "MIMO 模式不使用块状导频（内置 SYNC+训练符号）",
                         "导频索引仅影响帧比特数计算（n_data_sym = 符号数 − 导频数）"))
        if p["is_ofdm"] and p["n_pilots"] > 0 and not p["is_mimo"]:
            try:
                max_pilot = max(ast.literal_eval(self.pilot_indexes.text()))
                if max_pilot >= p["n_sym"]:
                    rows.append(("错误", "导频索引",
                                 f"最大值 {max_pilot} ≥ OFDM符号数 {p['n_sym']}",
                                 "减小导频索引或增加OFDM符号数"))
                else:
                    rows.append(("通过", "导频索引",
                                 f"{p['n_pilots']} 个导频, max={max_pilot} < {p['n_sym']}",
                                 "范围合法"))
            except (ValueError, SyntaxError):
                rows.append(("警告", "导频索引", "无法解析导频索引列表", "检查格式，如 [0, 16, 32]"))

        # ⑥ 编码匹配校验
        if p["is_ofdm"] and "RS（192,255）" in p["code_str"]:
            rows.append(("警告", "编码匹配",
                         "OFDM 模式建议使用 RS（11,15）",
                         "切换编码或使用参数测试模版 P07–P12"))

        # ⑦ 高阶调制 SNR 需求提示
        if p["nbps"] >= 8:
            rows.append(("提示", "SNR 需求",
                         f"{p['mod_str']} 误码瀑布区较高：LDPC 11/15 需 ≥26 dB，"
                         f"LDPC 14/15 需 ≥30 dB，RS 需 ≥33 dB（AWGN 恒等信道下实测）",
                         "在信道集成页提高 SNR，或在低 SNR 下改用 16/64QAM"))

        self._val_table.setRowCount(len(rows))
        for r, (level, param, desc, suggestion) in enumerate(rows):
            self._val_table.setItem(r, 0, QTableWidgetItem(level))
            self._val_table.setItem(r, 1, QTableWidgetItem(param))
            self._val_table.setItem(r, 2, QTableWidgetItem(desc))
            self._val_table.setItem(r, 3, QTableWidgetItem(suggestion))

    # ── 帧结构总览 ──
    def _refresh_frame_structure(self, p: dict) -> None:
        cp_total = p["cp_len"] * p["n_sym"]
        if p["polarized"]:
            ports_label = "1 / 2 / 3 / 4（单极化）" if self._scheme_id().startswith("singlepol") else "1H / 1V / 2H / 2V"
            rows = [("波形", "时域 OFDM"), ("物理端口", ports_label),
                    ("逻辑流数", str(p["n_streams"])), ("每流数据 OFDM 符号数", str(p["n_sym"])),
                    ("CP 样点数（每个物理端口）", str(cp_total)), ("单帧时间线样点数", str(p["n_frame"])),
                    ("同步／训练", "2 SYNC＋4 正交训练符号")]
        elif p["is_mimo"]:
            import math as _math
            blocks_per_stream = _math.ceil((p["n_sym"] - p["n_pilots"]) / p["n_streams"])
            rows = [
                ("保护间隔（前 32 + 后 32 样点）", "64"),
                (f"SYNC（2 × {p['n_sc']}+{p['cp_len']}）",
                 f"{2 * (p['n_sc'] + p['cp_len'])}"),
                (f"训练（{self.mimo_tx_ports.value()} × {p['n_sc']}+{p['cp_len']}）",
                 f"{self.mimo_tx_ports.value() * (p['n_sc'] + p['cp_len'])}"),
                (f"数据块（每流 {blocks_per_stream} × {p['n_sc']}+{p['cp_len']}，{p['n_streams']} 流并行）",
                 f"{blocks_per_stream * (p['n_sc'] + p['cp_len'])}"),
                ("帧总样点数（每帧均含上述开销）", f"{p['n_frame']}"),
                (f"净数据符号（{p['n_streams']} 路逻辑流合计）",
                 f"{p['n_data']}"),
            ]
        elif p["is_ofdm"]:
            rows = [
                ("前导码 (SYNC+SFD+CES)", f"{p['preamble_len']}"),
                (f"CP ({p['cp_len']} × {p['n_sym']} 符号)", f"{cp_total}"),
                (f"OFDM 数据 ({p['n_sym']} × {p['n_sc']})", f"{p['n_sym'] * p['n_sc']}"),
                (f"导频符号 ({p['n_pilots']} × {p['n_sc']})",
                 f"{p['n_pilots'] * p['n_sc']}"),
                ("帧总符号数", f"{p['n_frame']}"),
                (f"净数据符号 ({p['n_sym'] - p['n_pilots']} × {p['n_sc']})",
                 f"{p['n_data']}"),
            ]
        else:
            rows = [
                ("前导码 (SYNC+SFD+CES)", f"{p['preamble_len']}"),
                (f"CP ({p['cp_len']} × {p['n_sym']} blocks)", f"{cp_total}"),
                (f"数据块 ({p['n_sym']} × {p['n_sc']})", f"{p['n_sym'] * p['n_sc']}"),
                ("帧总符号数", f"{p['n_frame']}"),
                (f"净数据符号 ({p['n_sym']} × {p['n_sc']})", f"{p['n_data']}"),
            ]
        self._fs_table.setRowCount(len(rows))
        for r, (name, val) in enumerate(rows):
            self._fs_table.setItem(r, 0, QTableWidgetItem(name))
            self._fs_table.setItem(r, 1, QTableWidgetItem(val))

    # =================================================================
    # 信号源列表
    # =================================================================
    def _refresh_sources(self):
        return [
            self.mimo_scheme, self.mimo_tx_ports, self.mimo_rx_ports, self.mimo_streams,
            self.mimo_distance, self.mimo_spacing,
            self.link_mode, self.modulation, self.coding,
            self.scrambling, self.preamble,
            self.ofdm_subcarriers, self.pilot_indexes,
            self.rs_decode_mode, self.bit_source,
            self.seed_strategy,
            self.numeric_mode, self.fixed_word_length, self.fixed_fractional_length,
            self.fixed_rounding, self.fixed_saturation, self.range_statistics,
            self.pulse_shaping, self.oversampling_factor,
            self.bandwidth, self.fc,
            self.sample_rate, self.duration, self.rolloff_factor,
            self.subframe_length, self.subframe_num, self.cp_length,
            self.ofdm_symbols, self.chase_num, self.filter_span,
            self.enable_cfo_comp, self.enable_iq_comp, self.enable_ch_est,
            self.project_name, self.link_name, self.file_path_edit,
        ]

    # =================================================================
    # 槽函数
    # =================================================================
    def _on_preset_changed(self, idx: int) -> None:
        if idx < 0 or idx >= len(PRESET_KEYS):
            return
        preset = PRESET_TABLE[PRESET_KEYS[idx]]
        if "MIMO方案" in preset:
            self.link_mode.setCurrentText("MIMO-OFDM")
            self.mimo_scheme.setCurrentText(UI_SCHEMES[preset["MIMO方案"]])
            self._on_mimo_scheme_changed()
            return
        for name, widget in [("链路模式", self.link_mode),
                              ("调制", self.modulation),
                              ("编码", self.coding)]:
            i = widget.findText(preset[name])
            if i >= 0:
                widget.setCurrentIndex(i)

    def _on_bit_source_changed(self, _idx: int = 0) -> None:
        is_file = (self.bit_source.currentText() == "文件输入")
        self.file_path_edit.setEnabled(is_file)

    def _on_browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择数据文件", "", "所有文件 (*)")
        if path:
            self.bit_source.setCurrentText("文件输入")
            self.file_path_edit.setText(path)

    def _on_rs_decode_changed(self, _idx: int = 0) -> None:
        is_chase = (self.rs_decode_mode.currentText() == "Chase软译码")
        self.chase_num.setEnabled(is_chase)

    # =================================================================
    # 参数读写
    # =================================================================
    def get_basic_parameters(self) -> dict[str, object]:
        return {
            "工程名称": self.project_name.text(),
            "参数测试模版": self.preset_mode.currentText(),
            "链路名称": self.link_name.text(),
            "链路模式": self.link_mode.currentText(),
            "MIMO传输方案": self.mimo_scheme.currentText(),
            "MIMO发射端口数": self.mimo_tx_ports.value(), "MIMO接收端口数": self.mimo_rx_ports.value(),
            "MIMO逻辑流数": self.mimo_streams.value(), "MIMO距离": self.mimo_distance.value(),
            "MIMO阵元间距": self.mimo_spacing.value(), "_mimo_params": deepcopy(self._mimo_extra),
            "带宽": self.bandwidth.value(),
            "载频": self.fc.value(),
            "数据源配置": self.bit_source.currentText(),
            "文件地址": self.file_path_edit.text(),
            "数据子帧长度": self.subframe_length.value(),
            "单帧数据子帧数量": self.subframe_num.value(),
            "CP长度": self.cp_length.value(),
            "调制方式": self.modulation.currentText(),
            "信道编码类型": self.coding.currentText(),
            "RS译码方式": self.rs_decode_mode.currentText(),
            "Chase译码试探数": self.chase_num.value(),
            "扰码配置": self.scrambling.currentText(),
            "前导码配置": self.preamble.currentText(),
            "OFDM子载波数": self.ofdm_subcarriers.currentText(),
            "单帧OFDM符号数": self.ofdm_symbols.value(),
            "块状导频索引": self.pilot_indexes.text(),
            "波形成形": self.pulse_shaping.currentText(),
            "滚降因子": self.rolloff_factor.value(),
            "滤波器跨度": self.filter_span.value(),
            "过采样率": self.oversampling_factor.currentText(),
            "采样率": self.sample_rate.value(),
            "时长": self.duration.value(),
            "频偏补偿": self.enable_cfo_comp.currentText(),
            "IQ补偿": self.enable_iq_comp.currentText(),
            "信道估计与均衡": self.enable_ch_est.currentText(),
            "仿真数值模式": self.numeric_mode.currentText(),
            "定点字长": self.fixed_word_length.value(),
            "定点小数位": self.fixed_fractional_length.value(),
            "定点舍入": self.fixed_rounding.currentText(),
            "定点饱和": self.fixed_saturation.currentText(),
            "范围统计": self.range_statistics.currentText(),
            "_fixed_point": deepcopy(self._fixed_extra),
        }

    def get_run_parameters(self) -> dict[str, object]:
        return {
            "随机种子策略": self.seed_strategy.currentText(),
        }

    def get_all_parameters(self) -> dict[str, object]:
        result = {}
        result.update(self.get_basic_parameters())
        result.update(self.get_run_parameters())
        return result

    def set_all_parameters(self, params: dict[str, object]) -> None:
        # 批量设置时阻塞信号，最后统一刷新一次
        sources = self._refresh_sources()
        for w in sources:
            w.blockSignals(True)
        try:
            self._apply_params(params)
        finally:
            for w in sources:
                w.blockSignals(False)
            self._refresh_all()

    def _apply_params(self, params: dict[str, object]) -> None:
        scheme = scheme_from_ui(params)
        if scheme in SCHEMES and not scheme.endswith("soft_ldpc"):
            scheme = "dualpol_6stream_soft_ldpc"
        if scheme in SCHEMES:
            cfg = preset(scheme)
            defaults = {"链路模式": "MIMO-OFDM", "MIMO发射端口数": 4, "MIMO接收端口数": 4,
                "MIMO逻辑流数": cfg["num_spatial_streams"], "带宽": 30., "载频": 1000., "采样率": 30000.,
                "OFDM子载波数": "1024", "单帧OFDM符号数": 45, "CP长度": 32,
                "块状导频索引": "[]", "过采样率": "1x", "调制方式": "256QAM",
                "信道编码类型": "LDPC（1344,1440）" if scheme.endswith("soft_ldpc") else "无编码",
                "_mimo_params": {k: cfg[k] for k in ("ldpc_max_iter", "ldpc_decode_algorithm", "ldpc_min_sum_alpha", "ldpc_llr_clip")}}
            params = {**defaults, **params}
        self._mimo_extra = deepcopy(params.get("_mimo_params", {}))
        self.mimo_scheme.setCurrentText(UI_SCHEMES.get(scheme, UI_SCHEMES[LEGACY_SCHEME]))
        ports = 4 if scheme in SCHEMES else 2
        self.mimo_tx_ports.setValue(ports)
        self.mimo_rx_ports.setValue(ports)
        self.mimo_streams.setValue(6 if scheme in SCHEMES else ports)
        self.mimo_distance.setValue(float(params.get("MIMO距离", params.get("mimo_distance_m", 10.))))
        self.mimo_spacing.setValue(float(params.get("MIMO阵元间距", params.get("mimo_spacing_m", 0)) or 0))
        self._fixed_extra = deepcopy(params.get("_fixed_point", params.get("fixed_point", {})))
        numeric = self._fixed_extra
        fmt = numeric.get("default_format", {})
        from simulation.fixedpoint_config_bridge import numeric_mode_from_config
        self.numeric_mode.setCurrentText(params.get("仿真数值模式", numeric_mode_from_config(numeric)))
        self.fixed_word_length.setValue(int(params.get("定点字长", fmt.get("word_length", 16))))
        self.fixed_fractional_length.setMaximum(self.fixed_word_length.value() - 1)
        self.fixed_fractional_length.setValue(int(params.get("定点小数位", fmt.get("fractional_length", 12))))
        self.fixed_rounding.setCurrentText(str(params.get("定点舍入", fmt.get("rounding", "nearest_even"))))
        self.fixed_saturation.setCurrentText(params.get("定点饱和", "启用" if fmt.get("saturation", True) else "关闭"))
        self.range_statistics.setCurrentText(params.get("范围统计", "启用" if params.get("range_analysis", {}).get("enabled", False) else "关闭"))
        _set_combo(params, "参数测试模版", self.preset_mode)
        _set_text(params, "工程名称", self.project_name)
        _set_text(params, "链路名称", self.link_name)
        _set_combo(params, "链路模式", self.link_mode)
        if "链路模式" not in params and "波形类型" in params:
            # 旧工程兼容：波形类型 → 链路模式
            legacy = str(params["波形类型"])
            target = "SC" if "SC" in legacy and "OFDM" not in legacy else "SISO-OFDM"
            idx = self.link_mode.findText(target)
            if idx >= 0:
                self.link_mode.setCurrentIndex(idx)
        _set_dspin(params, "带宽", self.bandwidth)
        _set_dspin(params, "载频", self.fc)
        _set_combo(params, "数据源配置", self.bit_source)
        _set_text(params, "文件地址", self.file_path_edit)
        _set_spin(params, "数据子帧长度", self.subframe_length)
        _set_spin(params, "单帧数据子帧数量", self.subframe_num)
        _set_spin(params, "CP长度", self.cp_length)
        _set_combo(params, "调制方式", self.modulation)
        _set_combo(params, "信道编码类型", self.coding)
        _set_combo(params, "RS译码方式", self.rs_decode_mode)
        _set_spin(params, "Chase译码试探数", self.chase_num)
        _set_combo(params, "扰码配置", self.scrambling)
        _set_combo(params, "前导码配置", self.preamble)
        _set_combo(params, "OFDM子载波数", self.ofdm_subcarriers)
        _set_spin(params, "单帧OFDM符号数", self.ofdm_symbols)
        _set_text(params, "块状导频索引", self.pilot_indexes)
        _set_combo(params, "波形成形", self.pulse_shaping)
        _set_dspin(params, "滚降因子", self.rolloff_factor)
        _set_spin(params, "滤波器跨度", self.filter_span)
        _set_combo(params, "过采样率", self.oversampling_factor)
        _set_dspin(params, "采样率", self.sample_rate)
        _set_dspin(params, "时长", self.duration)
        _set_combo(params, "频偏补偿", self.enable_cfo_comp)
        _set_combo(params, "IQ补偿", self.enable_iq_comp)
        _set_combo(params, "信道估计与均衡", self.enable_ch_est)
        _set_combo(params, "随机种子策略", self.seed_strategy)


# -----------------------------------------------------------------
# 辅助函数
# -----------------------------------------------------------------
def _set_combo(params: dict, key: str, widget) -> None:
    if key in params:
        idx = widget.findText(str(params[key]))
        if idx >= 0:
            widget.setCurrentIndex(idx)


def _set_text(params: dict, key: str, widget: QLineEdit) -> None:
    if key in params:
        widget.setText(str(params[key]))


def _set_spin(params: dict, key: str, widget) -> None:
    if key in params:
        widget.setValue(int(params[key]))


def _set_dspin(params: dict, key: str, widget) -> None:
    if key in params:
        widget.setValue(float(params[key]))
