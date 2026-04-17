# ---------------------------------------------------------------------
#  QuantumMultiplier -- reference-accurate
# ---------------------------------------------------------------------
import random, os, sys
from typing import List
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit import Parameter, ParameterVector
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeMarrakesh
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler 
from qiskit_ibm_runtime.options.sampler_options import SamplerOptions
from mps_adapter import MPSCompression
here = os.path.dirname(__file__)
# Go up one level to quantum-transformer, and add that:
repo_pkg = os.path.abspath(os.path.join(here, os.pardir))
sys.path.append(repo_pkg)
from toolbox.Util_IOfunc import dateT2Str, iso_to_localtime
from datacircuits.ParametricQCrankV2 import  ParametricQCrankV2 as QCrankV2, qcrank_reco_from_yields
from datacircuits.qm import QuantumMultiplier
from time import time, localtime,mktime
import numpy as np
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

class QuantumMultiXY:
    """
    compute the batched XY product
    """

    def __init__(self, shots: int = 1024, nq_addr: int = 6,
                  nq_data: int = 2, backend=None, transpiler_seed=42):
        self.shots = shots
        self.nq_addr = nq_addr      # Determines capacity: 2**nq_addr
        self.nq_data = nq_data      # Always 2 for vector pairs
        self.backend = backend if backend else AerSimulator() # ideal
        # AerSimulator.from_backend(FakeMarrakesh())  # or use a real backend
        self.transpiler_seed = transpiler_seed
        
        # Build template circuit for dot product computation
        self._setup_quantum_circuit()

    @property
    def numQubits(self):
        """Return the number of qubits needed"""
        return (self.nq_addr, self.nq_data)

    def _setup_quantum_circuit(self):
        # Build template circuit (you'll need to define these properly)
        nq_addr, nq_data = self.numQubits  # You need to define this property
        self.qcrankObj = QCrankV2(nq_addr, nq_data, measure=False, barrier=False)    
        qcP = self.qcrankObj.circuit  # parametrized raw qcrank circuit

        # Attached EHands multiplier on last 2 data qubits
        qcP.barrier()
        qa0 = nq_addr
        qcP.rz(np.pi/2, qa0+1)
        qcP.cx(qa0, qa0+1)
        qcP.barrier()
        
        # Assemble final circuit
        qra = QuantumRegister(nq_addr, 'a')
        qrd = QuantumRegister(nq_data, 'd')
        cr = ClassicalRegister(nq_addr+1, 'c')
        qc1 = QuantumCircuit(qra, qrd, cr)
        qcP = qc1.compose(qcP)
        qcP.measure(qrd[1],0)
        for i in range(nq_addr):     qcP.measure(qra[i],nq_addr-i)  # order must be reversed
        # print(qcP)
        # Transpile the circuit
        depth = qcP.depth()
        print("QuantumMultiXY circuit depth:", depth)
        qcT = transpile(qcP, self.backend, optimization_level=3, 
                       seed_transpiler=self.transpiler_seed)
        self.qcrankObj.circuit = qcT
        
    def evaluate(self, inp_udata):
        """
        Evaluate batched element-wise multiplications
        
        Args:
            inp_udata: numpy array of shape (batch_size, 2, features)
                      where each entry contains [Q_vector, K_vector]
                      
        Returns:
            numpy array of shape (batch_size, features) containing element-wise products
        """
        
        # Bind data to quantum circuit
        self.qcrankObj.bind_data(inp_udata)
        
        # Instantiate circuits for all vector pairs
        qcEL = self.qcrankObj.instantiate_circuits()
        
        # Setup sampler
        options = SamplerOptions()
        options.default_shots = self.shots
        sampler = Sampler(mode=self.backend, options=options)
        
        # Run quantum circuits
        T0 = time()
        job = sampler.run(tuple(qcEL))
        
        # Process results using your ORIGINAL harvest function
        md = {
            'payload': {
                'nq_addr': self.nq_addr,
                'nq_data': self.nq_data
            }
        }
        bigD = {}
        
        # Use your existing harvest function unchanged
        result_data = harvest_sampler_results(job, md, bigD, T0)
        
        # Return the dot product results
        return result_data['rec_udata']  # Shape: (batch_size, 1, features)

def harvest_sampler_results(job, md, bigD, T0=None):  # many circuits
    pmd = md['payload']
    qa = {}
    jobRes = job.result()
   
    jobMetr = job.metrics()    
    
    if T0 != None:  # when run locally
        elaT = time() - T0
        print(' job done, elaT=%.1f min' % (elaT/60.))
        qa['running_duration'] = elaT
        qa['timestamp_running'] = dateT2Str(localtime())

    else:
        jobMetr = job.metrics()
        t1 = iso_to_localtime((jobMetr['timestamps']['running']))
        qa['timestamp_running'] = dateT2Str(t1)
        qa['quantum_seconds'] = jobMetr['usage']['quantum_seconds']
        qa['all_circ_executions'] = jobMetr['executions']
        
        if jobMetr['num_circuits'] > 0:
            qa['one_circ_depth'] = jobMetr['circuit_depths'][0]
        else:
            qa['one_circ_depth'] = None
                
    nCirc = len(jobRes)  # number of circuit in the job
    jstat = str(job.status())
    
    countsL = [jobRes[i].data.c.get_counts() for i in range(nCirc)]

    # collect job performance info
    res0cl = jobRes[0].data.c
    qa['status'] = jstat
    qa['num_circ'] = nCirc
    qa['shots'] = res0cl.num_shots
    qa['num_clbits'] = res0cl.num_bits
    md['job_qa'] = qa
    
    # Use your existing qcrank_reco_from_yields function
    bigD['rec_udata'], bigD['rec_udata_err'] = qcrank_reco_from_yields(
        countsL, pmd['nq_addr'], 1)

    return bigD

def quantum_dot_product_vectorized(Q, K, compressor=None):
    batch, seq_len, features = Q.shape

    # Convert to numpy
    Q_np = Q.detach().numpy() if hasattr(Q, 'detach') else Q
    K_np = K.detach().numpy() if hasattr(K, 'detach') else K

    orig_features = Q_np.shape[-1]

    # Optional compression step
    if compressor is not None:
        print("Original shape:", Q_np.shape)
        Q_np = compressor.compress_batch(Q_np)
        K_np = compressor.compress_batch(K_np)
        print("Compressed shape:", Q_np.shape)
        compressed_features = Q_np.shape[-1]
        compression_ratio = orig_features / compressed_features
        print(f"Feature compression: {orig_features} to {compressed_features}")
        print(f"Compression ratio: {compression_ratio:.2f}x")

    # Compression may change feature dimension
    batch, seq_len, features = Q_np.shape

    total_pairs = batch * seq_len * seq_len
    nq_addr = int(np.ceil(np.log2(max(1, total_pairs))))
    max_entries = 2**nq_addr

    print(f"Computing Q·K^T with shape ({batch}, {seq_len}, {seq_len})")
    print(f"Feature dimension used: {features}")
    print(f"Total pairs needed: {total_pairs}")
    print(f"Using nq_addr: {nq_addr}")

    # Prepare input data: shape (max_entries, 2, features)
    inp_udata = np.zeros((max_entries, 2, features))

    pair_idx = 0
    for b in range(batch):
        for i in range(seq_len):
            for j in range(seq_len):
                if pair_idx < max_entries:
                    inp_udata[pair_idx, 0, :] = Q_np[b, i, :]
                    inp_udata[pair_idx, 1, :] = K_np[b, j, :]
                pair_idx += 1

    qm = QuantumMultiXY(
        shots=5000,
        nq_addr=nq_addr,
        nq_data=2,
    )

    element_products = qm.evaluate(inp_udata)

    # Sum over feature dimension to get dot products
    dot_products = np.sum(element_products[:total_pairs, 0, :], axis=-1)

    attention_scores = dot_products.reshape(batch, seq_len, seq_len)

    return torch.tensor(attention_scores, dtype=torch.float32)

def test_quantum_vs_classical_dot_batched():
    torch.manual_seed(42)
    batch, seq_len, features = 10, 10, 10
    Q = np.random.uniform(-1, 1., size = (batch, seq_len, features))
    K = np.random.uniform(-1, 1., size = (batch, seq_len, features))
    Q = torch.tensor(Q, dtype=torch.float32)
    K = torch.tensor(K, dtype=torch.float32)
        # -----------------------------
    # Classical reference
    # -----------------------------
    S_classical = torch.einsum('bij,bkj->bik', Q, K)
    print("Classical dot product matrix:\n", S_classical[0])
    print("Classical shape:", S_classical.shape)

    # -----------------------------
    # A: Baseline quantum
    # -----------------------------
    print("\n===== A: Baseline quantum (no compression) =====")
    S_quantum_base = quantum_dot_product_vectorized(Q, K, compressor=None)
    print("Baseline quantum matrix:\n", S_quantum_base[0])
    print("Baseline quantum shape:", S_quantum_base.shape)

    # -----------------------------
    # B: MPS-compressed quantum
    # -----------------------------
    print("\n===== B: MPS-compressed quantum =====")
    compressor = MPSCompression(tensor_shape=(2, 5), out_dim=6)
    S_quantum_mps = quantum_dot_product_vectorized(Q, K, compressor=compressor)
    print("MPS quantum matrix:\n", S_quantum_mps[0])
    print("MPS quantum shape:", S_quantum_mps.shape)

    # -----------------------------
    # Error calculations
    # -----------------------------
    diff_base = S_quantum_base - S_classical
    diff_mps = S_quantum_mps - S_classical

    mae_base = diff_base.abs().mean().item()
    max_err_base = diff_base.abs().max().item()
    success_base = (diff_base.abs() < 0.07).float().mean().item()

    mae_mps = diff_mps.abs().mean().item()
    max_err_mps = diff_mps.abs().max().item()
    success_mps = (diff_mps.abs() < 0.07).float().mean().item()

    print("\n===== Comparison vs Classical =====")
    print(f"Baseline MAE: {mae_base:.4f}")
    print(f"Baseline Max Error: {max_err_base:.4f}")
    print(f"Baseline Success Rate (|diff| < 0.07): {success_base*100:.1f}%")

    print(f"MPS MAE: {mae_mps:.4f}")
    print(f"MPS Max Error: {max_err_mps:.4f}")
    print(f"MPS Success Rate (|diff| < 0.07): {success_mps*100:.1f}%")

    # Improvement / degradation summary
    print("\n===== A/B Summary =====")
    print(f"MAE change (MPS - Baseline): {mae_mps - mae_base:+.4f}")
    print(f"Max error change (MPS - Baseline): {max_err_mps - max_err_base:+.4f}")
    print(f"Success-rate change (MPS - Baseline): {(success_mps - success_base)*100:+.1f}%")

    # -----------------------------
    # Plotting: compare absolute errors
    # -----------------------------
    import matplotlib.pyplot as plt
    roys_fontset(plt)

    fig, axs = plt.subplots(1, 3, figsize=(16, 5))

    # Histogram: baseline
    abs_diff_base = diff_base.abs().flatten().numpy()
    axs[0].hist(abs_diff_base, bins=20, color='skyblue', edgecolor='black')
    axs[0].set_title("Baseline Error")
    axs[0].set_xlabel("Absolute Difference")
    axs[0].set_ylabel("Count")
    axs[0].set_xlim(left=0)

    # Histogram: MPS
    abs_diff_mps = diff_mps.abs().flatten().numpy()
    axs[1].hist(abs_diff_mps, bins=20, color='lightgreen', edgecolor='black')
    axs[1].set_title("MPS Error")
    axs[1].set_xlabel("Absolute Difference")
    axs[1].set_ylabel("Count")
    axs[1].set_xlim(left=0)

    # Heatmap: baseline vs MPS on first batch
    err_base = diff_base[0].abs().numpy()
    err_mps = diff_mps[0].abs().numpy()

    # show MPS error heatmap by default
    im = axs[2].imshow(err_mps, cmap="Blues", vmin=0, vmax=max(err_base.max(), err_mps.max()))
    axs[2].set_title("MPS Error Heatmap")
    axs[2].set_xlabel("K index")
    axs[2].set_ylabel("Q index")
    plt.colorbar(im, ax=axs[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    os.makedirs('exploratory/out', exist_ok=True)
    plt.savefig('exploratory/out/qttention_ab_test.pdf')
    plt.close()

def roys_fontset(plt):
    print('load Roys fontest')
    plt.rcParams['axes.spines.right'] = True
    plt.rcParams['axes.spines.top'] = True
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42
    #plt.rcParams['text.usetex'] = True  #Needs new Docker image

    tick_major = 6
    tick_minor = 4
    plt.rcParams["xtick.major.size"] = tick_major
    plt.rcParams["xtick.minor.size"] = tick_minor
    plt.rcParams["ytick.major.size"] = tick_major
    plt.rcParams["ytick.minor.size"] = tick_minor

    font_small = 12
    font_medium = 13
    font_large = 18
    plt.rc('font', size=font_large)          # controls default text sizes
    plt.rc('axes', titlesize=font_large)    # fontsize of the axes title
    plt.rc('axes', labelsize=font_large)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=font_large)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=font_large)    # fontsize of the tick labels
    
    plt.rc('figure', titlesize=font_large)   # fontsize of the figure title

    # legend box
    plt.rc('legend', frameon=False)  # remove it the frame
    plt.rc('legend', fontsize=font_large)    # legend fontsize
    
if __name__ == "__main__":
    test_quantum_vs_classical_dot_batched()
