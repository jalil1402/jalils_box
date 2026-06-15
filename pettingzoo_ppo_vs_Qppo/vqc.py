from qiskit import QuantumCircuit, ParameterVector
import matplotlib.pyplot as plt

# Parameters for 6 qubits and 3 layers
n_qubits = 6
n_layers = 3
x = ParameterVector('x', n_qubits)  # Latent inputs
theta = ParameterVector('θ', n_qubits * n_layers * 2) # Weights

qc = QuantumCircuit(n_qubits)

# 1. State Preparation (Angle Encoding)
qc.barrier(label="Encoding")
for i in range(n_qubits):
    qc.rz(x[i], i)
    qc.ry(x[i], i)

# 2. Variational Layers
for l in range(n_layers):
    qc.barrier(label=f"Layer {l+1}")
    # Parameterized Rotations
    for i in range(n_qubits):
        qc.ry(theta[l*n_qubits + i], i)
        qc.rz(theta[l*n_qubits + i + n_qubits], i)
    
    # Circular Entanglement (The "Social Awareness" logic)
    for i in range(n_qubits):
        qc.cx(i, (i + 1) % n_qubits)

# 3. Measurement
qc.barrier(label="Measurement")
qc.measure_all()

# Draw and save
qc.draw(output='mpl', style='iqx', filename='ppo_q_circuit.png')
plt.show()