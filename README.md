# 802.15.3dTHzPHY
# 2025 11.18 Created

新增模块级浮点/定点仿真、范围分析与成对比较，使用说明见
[定点仿真文档](docs/fixed_point_simulation.md)。默认仍执行原浮点链路。

MIMO-OFDM 前端提供 2×2 双流、两空间位置双极化六流、四空间位置单极化六流三种方案，两个六流方案均使用过载预编码、同步时域链路与标准 LDPC。说明见 [MIMO 接入文档](docs/Polarized_MIMO_Integration.md)。

两个六流方案的浮点/整数定点 BER–Eb/N0 成对测量支持逐帧保存、断点续算和尾部加深统计，见 [时域 BER 评估说明](docs/mimo_ebn0_evaluation.md)。

功能测试页支持四种链路的浮/定点精度验证、可配置的2×2/4×4总PHY速率测试，以及两种1Tbps六流BER配置；参数约束与采样说明见 [功能测试说明](docs/functional_test_numeric_mimo.md)。
