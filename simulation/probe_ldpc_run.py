"""探测:LDPC(1440,1056) 维度确认、浮点/定点边界模式配对耗时与误码水平(临时脚本)。"""
import time
from params.PHYParams import PHYParams
from simulation.fixedpoint_comparison import run_float_fixed_comparison
from utils.Coder import ieee802153d_1440_dimensions

FRAME_SAMPLE_LENGTH = {"ofdm": 46080, "sc-fde": 24480}


def make_params(link, snr):
    params = PHYParams()
    params.update(
        link_mode=link,
        NCBPS=4,                                     # 16QAM
        code_type="LDPC",
        ldpc_matrix_type="ieee802153d_1440",
        ldpc_standard_rate="11/15",                  # (n,k) = (1440,1056)
        SNRdB=snr,
        enable_iq_compensation=False,
        enable_multipath=False, enable_cfo=False,
        enable_iq_imbalance=False, enable_pa=False,
        duration=None,
        sample_length=FRAME_SAMPLE_LENGTH[link],
    )
    return params


if __name__ == "__main__":
    print("LDPC 11/15 维度:", ieee802153d_1440_dimensions("11/15"))
    for link in ("ofdm", "sc-fde"):
        for snr in (8, 12):
            params = make_params(link, snr)
            start = time.time()
            result = run_float_fixed_comparison(params, {"enable_fixed": True},
                                                {"seed": 2026, "range_analysis": False})
            elapsed = time.time() - start
            m = result["float"]
            print(f"[{link}] SNR={snr:>2}dB 耗时 {elapsed:.0f}s | 信息比特 {m['bits']} "
                  f"(有效 {m['bits'] - m['missing_bits']}) | 浮点BER {m['ber']:.3e} "
                  f"({m['bit_errors']}/{m['bits']}) | 定点BER {result['fixed']['ber']:.3e} | "
                  f"长度失配 {m['length_mismatch']} | 长度事件 {m.get('length_events')}")
