from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QGridLayout, QLabel, QTabWidget, QWidget

from thz_sim_ui.data.mock_data import RECENT_TASKS
from thz_sim_ui.widgets.charts import TextSummaryCard
from thz_sim_ui.widgets.common import PlaceholderList, TwoColumnMetricGrid
from thz_sim_ui.widgets.forms import combo, make_form_group
from thz_sim_ui.widgets.workbench import WorkbenchPage


class ProjectImageCard(QWidget):
    def __init__(self, title: str, image_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.image_name = image_name
        layout = QGridLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        header = QLabel(title)
        header.setStyleSheet("font-weight: bold; font-size: 11px;")
        layout.addWidget(header, 0, 0)
        self.image_label = QLabel("等待加载图表...")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setWordWrap(True)
        self.image_label.setMinimumHeight(280)
        self.image_label.setStyleSheet("background: #FAFBFE; border: 1px solid #E6ECF6;")
        layout.addWidget(self.image_label, 1, 0)
        self._original_pixmap: QPixmap | None = None

    def set_image_path(self, path: Path | None) -> None:
        if path is None or not path.exists():
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText(f"未找到：{self.image_name}")
            self._original_pixmap = None
            return
        try:
            pixmap = QPixmap(str(path))
            if pixmap.isNull():
                self.image_label.setText(f"图表生成中：{self.image_name}")
                return
            self._original_pixmap = pixmap
            self.image_label.setText("")
            self._update_pixmap()
        except Exception:
            self.image_label.setText(f"加载失败：{self.image_name}")

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_pixmap()

    def _update_pixmap(self) -> None:
        if self._original_pixmap is None:
            return
        sz = self.image_label.size()
        if sz.width() <= 0 or sz.height() <= 0:
            return
        scaled = self._original_pixmap.scaled(sz, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.image_label.setPixmap(scaled)


class ResultAnalysisPage(WorkbenchPage):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("结果分析", "查看单方案仿真结果。", parent)

        # ── 左侧：仅保留任务选择 ──
        self.task = combo([])
        self._known_task_names: list[str] = []
        self._refresh_task_options()
        self.task.currentTextChanged.connect(self.load_task_results)

        self.add_left_widget(make_form_group("结果筛选", [
            ("任务", self.task),
        ]))
        self.add_left_widget(PlaceholderList("说明", [
            "仅显示已完成仿真任务",
            "任务选择后自动加载图表",
            "图表来自工程目录 transmitter/channel/receiver 子文件夹",
        ]))
        self.add_left_stretch()

        # ── 发射端结果 ──
        self.tx_time = ProjectImageCard("时域包络", "transmitter_time.png")
        self.tx_spectrum = ProjectImageCard("频谱图", "transmitter_spectrum.png")
        self.tx_papr = ProjectImageCard("PAPR CCDF", "transmitter_papr.png")
        self.tx_histogram = ProjectImageCard("幅度分布", "transmitter_histogram.png")

        # ── 信道结果 ──
        ch_items = [
            ("RX时域波形", "channel_time.png"),
            ("RX频谱", "channel_spectrum.png"),
            ("RX星座图", "channel_constellation.png"),
            ("RX功率分布", "channel_power.png"),
        ]
        self._ch_cards = [ProjectImageCard(t, f) for t, f in ch_items]

        # ── 接收端结果 ──
        rx_items = [
            ("匹配滤波频谱", "rx_mf_spectrum.png"),
            ("均衡后星座图", "rx_eq_constellation.png"),
        ]
        self._rx_cards = [ProjectImageCard(t, f) for t, f in rx_items]

        # ── 四 Tab ──
        self._metrics_tab_layout = QGridLayout()
        tabs = QTabWidget()
        tabs.addTab(self._grid_tab([self.tx_time, self.tx_spectrum,
                                     self.tx_papr, self.tx_histogram]), "发射端结果")
        tabs.addTab(self._grid_tab(self._ch_cards), "信道结果")
        tabs.addTab(self._grid_tab(self._rx_cards, cols=1), "接收端结果")
        tabs.addTab(self._build_metrics_tab(), "指标统计")
        self.add_right_widget(tabs)

        self._all_cards = [self.tx_time, self.tx_spectrum,
                           self.tx_papr, self.tx_histogram] + self._ch_cards + self._rx_cards

        self.load_last_completed_task_results()

    # ── 布局 ──
    def _grid_tab(self, cards: list[ProjectImageCard], cols: int = 2) -> QWidget:
        panel = QWidget()
        layout = QGridLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        for i, card in enumerate(cards):
            layout.addWidget(card, i // cols, i % cols)
        return panel

    # ── 指标统计 Tab ──
    def _build_metrics_tab(self) -> QWidget:
        panel = QWidget()
        panel.setLayout(self._metrics_tab_layout)
        self._metrics_tab_layout.setContentsMargins(8, 8, 8, 8)
        self._metrics_tab_layout.setSpacing(10)
        return panel

    def _update_metrics(self, folder: Path | None) -> None:
        # 清空重建
        while self._metrics_tab_layout.count():
            item = self._metrics_tab_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if folder is None:
            card = TextSummaryCard("指标统计", ["无指标数据（未选择仿真任务）"])
            self._metrics_tab_layout.addWidget(card, 0, 0)
            return

        path = folder / "metrics.json"
        if not path.exists():
            card = TextSummaryCard("指标统计", ["无指标数据（metrics.json 未找到）"])
            self._metrics_tab_layout.addWidget(card, 0, 0)
            return

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        def _fmt(v, spec=".4f"):
            if v is None:
                return "—"
            try:
                fv = float(v)
                if not np.isfinite(fv):
                    return "—"
            except (TypeError, ValueError):
                return str(v)
            return f"{fv:{spec}}"

        eb_n0_db = data.get("EbN0_dB")
        if eb_n0_db is None:
            # 兼容旧任务生成的 metrics.json：由实际谱效和 BER 还原
            # 不含误码修正的名义谱效，再由 SNR 换算 Eb/N0。
            try:
                snr = float(data.get("SNRdB"))
                ber = float(data.get("ber"))
                actual_se = float(data.get("spectral_efficiency_bps_per_hz"))
                nominal_se = actual_se / (1.0 - ber)
                if np.isfinite(nominal_se) and nominal_se > 0:
                    eb_n0_db = snr - 10.0 * np.log10(nominal_se)
            except (TypeError, ValueError, ZeroDivisionError):
                eb_n0_db = None

        rows = [
            ("SNR", f"{_fmt(data.get('SNRdB'))} dB"),
            ("Eb/N0", f"{_fmt(eb_n0_db)} dB"),
            ("BER", _fmt(data.get("ber"), ".3e")),
            ("理论速率",
             f"{_fmt(_th / 1e9 if (_th := (data.get('theoretical_rate_bps') or data.get('theoretical_net_rate_bps'))) else None, '.2f')} Gbps"),
            ("实际速率",
             f"{_fmt((_actual or 0) / 1e9, '.2f')} Gbps"
             if (_actual := (data.get('actual_rate_bps') or data.get('raw_throughput_bps'))) is not None else "-"),
            ("实际谱效",
             f"{_fmt(data.get('spectral_efficiency_bps_per_hz'))} bit/s/Hz"),
        ]
        if data.get("mimo_channel_nmse") is not None:
            rows.append(("MIMO NMSE",
                         _fmt(data.get("mimo_channel_nmse"), ".3e")))
        if data.get("mimo_mean_condition_number") is not None:
            rows.append(("信道条件数",
                         _fmt(data.get("mimo_mean_condition_number"))))

        grid = TwoColumnMetricGrid(rows)
        notes = TextSummaryCard("统计计算过程说明", [
            "BER = 错误比特数 / 比较比特总数（发端信息比特 vs 收端译码比特）",
            "Eb/N0 = SNR − 10log₁₀(实际谱效)，实际谱效 = 实际速率 / 标称带宽",
            "实际速率 = 实际发送的信息比特总数 / 波形实测总时长",
            "理论速率 = Rs × log₂M × 空间流数 × ηc × ηf"
            "（ηc=码率；ηf=数据符号/帧总符号，按帧结构推导，与参数配置页同定义）",
            "MIMO 帧结构：每帧 = 保护 64 + (2 SYNC + 2 训练 + 数据块) × (n_sc+cp)，"
            "逐帧均含完整前导开销（ηf 按单流时间线计算）",
            "实际速率与理论速率的差异主要来源于帧取整和数据补零",
            "MIMO 指标仅在启用 MIMO 仿真时显示",
        ] if data.get("simulation_domain") not in {"frequency_equivalent", "time_domain"} else [
            f"传输方案：{data.get('mimo_scheme')}，{data.get('physical_ports')} 个物理端口，{data.get('logical_streams')} 路逻辑流",
            f"物理布局：{data.get('spatial_positions', '—')} 个空间位置，{data.get('polarizations', '—')} 种极化",
            data.get("model_assumptions", "频域等效双极化 LOS 模型"),
            f"LDPC 矩阵：{data.get('mimo_ldpc_profile', '不适用（无编码）')}",
            "Eb/N0 按含 CP 与码率的名义谱效换算；实际信息速率另外排除末尾填充。",
            ("执行重复同步、CFO 估计/补偿与训练信道估计，速率包含前导与训练开销。" if data.get("simulation_domain") == "time_domain" else
             "时域波形由频域网格合成，仅用于显示；不代表执行过同步或信道估计。"),
            f"联合检测耗时：{_fmt(data.get('detection_seconds'))} s",
        ])
        self._metrics_tab_layout.addWidget(grid, 0, 0, 1, 2)
        self._metrics_tab_layout.addWidget(notes, 1, 0)
        self._metrics_tab_layout.setRowStretch(2, 1)

    # ── 任务列表刷新 ──
    def _refresh_task_options(self, force: bool = False) -> None:
        completed = [t for t in RECENT_TASKS if t.status == "已完成"]
        names = [t.name for t in completed] or ["TASK-001"]
        if names == self._known_task_names and not force:
            return
        self._known_task_names = names
        cur = self.task.currentText()
        self.task.clear()
        self.task.addItems(names)
        if cur in names:
            self.task.setCurrentText(cur)
        elif self.task.count() > 0:
            self.task.setCurrentIndex(0)

    def load_last_completed_task_results(self) -> None:
        self.load_task_results()

    def load_task_results(self) -> None:
        folder = self._get_project_folder()
        if folder is None:
            for c in self._all_cards:
                c.set_image_path(None)
            self._update_metrics(None)
            return
        tx_dir = folder / "transmitter"
        ch_dir = folder / "channel"
        rx_dir = folder / "receiver"

        self.tx_time.set_image_path(tx_dir / self.tx_time.image_name if tx_dir.exists() else None)
        self.tx_spectrum.set_image_path(tx_dir / self.tx_spectrum.image_name if tx_dir.exists() else None)
        self.tx_papr.set_image_path(tx_dir / self.tx_papr.image_name if tx_dir.exists() else None)
        self.tx_histogram.set_image_path(tx_dir / self.tx_histogram.image_name if tx_dir.exists() else None)

        for c in self._ch_cards:
            c.set_image_path(ch_dir / c.image_name if ch_dir.exists() else None)
        for c in self._rx_cards:
            c.set_image_path(rx_dir / c.image_name if rx_dir.exists() else None)

        self._update_metrics(folder)

    def _get_project_folder(self) -> Path | None:
        name = self.task.currentText()
        completed = [t for t in RECENT_TASKS if t.status == "已完成"]
        task = next((t for t in completed if t.name == name), None)
        if task and task.result_path:
            folder = Path(task.result_path)
            if folder.exists():
                return folder
        window = self.window()
        if hasattr(window, "current_project_folder") and window.current_project_folder:
            folder = Path(window.current_project_folder)
            if folder.exists():
                return folder
        return None

    def refresh_from_tasks(self, tasks: list) -> None:
        self._refresh_task_options(force=True)

    def get_all_parameters(self) -> dict[str, object]:
        return {"任务": self.task.currentText()}
