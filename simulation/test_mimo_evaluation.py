import numpy as np
import pytest
from fixedpoint import arithmetic as ar
from fixedpoint.array import FixedPointArray
from fixedpoint.format import FixedPointFormat
from fixedpoint.kernels.matrix import fixed_matmul
from simulation.test_fixedpoint_overloaded import integer_exhaustive


@pytest.mark.parametrize("rounding",["nearest_even","nearest_away","toward_zero","floor","ceil"])
@pytest.mark.parametrize("saturation",[True,False])
def test_vectorized_matmul_preserves_scalar_inner_order(rounding,saturation):
    fmt = FixedPointFormat(8,4,rounding=rounding,saturation=saturation,overflow_policy="wrap")
    rng = np.random.default_rng(83)
    a = ar.quantize(rng.normal(size=(3,4))*4+1j*rng.normal(size=(3,4)),fmt)
    b = ar.quantize(rng.normal(size=(4,7))*4+1j*rng.normal(size=(4,7)),fmt)
    expected = np.empty((3,7),complex)
    def item(array,index):
        return FixedPointArray(array.real[index],array.format,array.imag[index])
    for row in range(3):
        for col in range(7):
            value = ar.quantize(0j,fmt)
            for k in range(4):
                value = ar.add(value,ar.mul(item(a,(row,k)),item(b,(k,col)),fmt),fmt)
            expected[row,col] = value.dequantize()
    np.testing.assert_array_equal(fixed_matmul(a,b,fmt).dequantize(),expected)


def test_metric_stage_integer_search_matches_independent_full_enumeration():
    from fixedpoint.kernels.overloaded import checked_distance_differences
    from receiver.PolarizedSearch import LEVELS,LABELS
    levels = np.rint(LEVELS*256).astype(np.int64)
    r,c,z = np.array([181,47,-33,201]),np.array([61,-39,43,80]),np.array([-15837,33481,17884,-14627])
    axes = np.column_stack((np.repeat(levels,16),np.tile(levels,16)))
    a,b = np.repeat(axes,256,axis=0),np.tile(axes,(256,1))
    pred = np.column_stack((r[0]*a[:,0]+r[1]*b[:,0]-r[2]*b[:,1],r[0]*a[:,1]+r[1]*b[:,1]+r[2]*b[:,0],r[3]*b[:,0],r[3]*b[:,1]))
    minima = np.full((3,8,2),np.iinfo(np.int64).max,np.int64)
    for third,(sr,si) in enumerate(axes):
        contribution = np.array([c[0]*sr-c[1]*si,c[0]*si+c[1]*sr,c[2]*sr-c[3]*si,c[2]*si+c[3]*sr])
        residual = ar.round_ratio(z-pred-contribution,64,"nearest_even")
        d = np.sum(residual*residual,axis=1).reshape(256,256)
        for bit in range(8):
            for value in (0,1):
                mask = LABELS[:,bit] == value
                minima[0,bit,value] = min(minima[0,bit,value],d[mask].min())
                minima[1,bit,value] = min(minima[1,bit,value],d[:,mask].min())
            value = LABELS[third,bit]
            minima[2,bit,value] = min(minima[2,bit,value],d.min())
    np.testing.assert_array_equal(checked_distance_differences(r[None],z[None],c[None],levels,6,0)[0],minima[:,:,1]-minima[:,:,0])


@pytest.mark.parametrize("rate",["14/15","11/15"])
def test_fast_float_ldpc_is_equivalent_to_reference(rate):
    from params.PHYParams import PHYParams
    from utils.Coder import LDPCCoder
    p=PHYParams();p.update(code_type="LDPC",ldpc_matrix_type="ieee802153d_1440",ldpc_standard_rate=rate,ldpc_decode_algorithm="normalized_min_sum",ldpc_max_iter=12,ldpc_llr_clip=50.)
    coder = LDPCCoder(p)
    rng = np.random.default_rng(314)
    for scale in (.5,2.,6.):
        bits = rng.integers(0,2,coder.k,dtype=np.uint8)
        encoded = coder.encode(bits)
        llr = (1.-2.*encoded)*scale+rng.normal(size=coder.n)*2.
        a = coder._decode_block(llr)
        b = coder._decode_block_fast(llr)
        np.testing.assert_array_equal(a[0],b[0])
        np.testing.assert_array_equal(a[1],b[1])
        assert a[2:] == b[2:]


def test_adaptive_checkpoint_stopping_and_resume_statistics():
    from types import SimpleNamespace
    from simulation.mimo_ebn0_evaluation import aggregate,enough
    side = dict(bits=100000,bit_errors=200,blocks=100,block_errors=20,frames=1,frame_errors=1,missing_bits=0,extra_bits=0)
    trial=dict(float=side,fixed=side,wall_seconds=.1)
    cfg=SimpleNamespace(min_runs=3,min_bits=300000,target_errors=500,target_error_frames=3,zero_bits=1000000,max_bits=2000000)
    assert not enough(aggregate([trial,trial]),cfg)
    assert enough(aggregate([trial,trial,trial]),cfg)


def test_batched_integer_sync_matches_scalar_reference():
    from types import SimpleNamespace
    from simulation.mimo_ebn0_evaluation import parameters,fixed_profile
    from receiver.MIMOReceiverProcessor import MIMOReceiverProcessor
    p=parameters("dualpol_6stream_soft_ldpc")
    p.update(fixed_point=fixed_profile(p))
    template = np.random.default_rng(8).normal(size=12)+1j*np.random.default_rng(9).normal(size=12)
    frame=dict(nfft=8,cp_length=4,block_length=12)
    front=MIMOReceiverProcessor(p,SimpleNamespace(tx_signal_dict=dict(mimo_frame=frame)))
    received = np.random.default_rng(94).normal(size=(4,30))*.1+1j*np.random.default_rng(95).normal(size=(4,30))*.1
    ctx,mid=front.fixed_context,"mimo.rx.synchronization"
    template = ctx.quantize(template,mid,role="coefficient")
    received = ctx.quantize(received,mid,role="input")
    reference=[]
    for offset in range(4):
        first,second=received[:,offset:offset+12],received[:,offset+12:offset+24]
        cross=ctx.sum(ctx.mul(np.conj(first),second,mid,role="product"),mid,role="accumulator",input_role="product")
        e1=np.real(ctx.sum(ctx.mul(first,np.conj(first),mid,role="product"),mid,role="denominator",input_role="product"))
        e2=np.real(ctx.sum(ctx.mul(second,np.conj(second),mid,role="product"),mid,role="denominator",input_role="product"))
        denominator=ctx.mul(e1,e2,mid,role="denominator",a_role="denominator",b_role="denominator")
        crosspower=np.real(ctx.mul(cross,np.conj(cross),mid,role="denominator",a_role="accumulator",b_role="accumulator"))
        coherence=ctx.div(crosspower,denominator,mid,role="weight",a_role="denominator",b_role="denominator")
        correlation=ctx.matmul(first,np.conj(template)[:,None],mid,role="accumulator",b_role="coefficient")
        power=np.real(ctx.mul(correlation,np.conj(correlation),mid,role="product",a_role="accumulator",b_role="accumulator"))
        total=ctx.sum(power,mid,role="accumulator",input_role="product")
        reference.append(ctx.mul(total,coherence,mid,role="accumulator",a_role="accumulator",b_role="weight"))
    np.testing.assert_array_equal(front._integer_repeated_sync(received,template,3)[1],reference)
