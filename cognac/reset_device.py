from qiskit_ibm_runtime import QiskitRuntimeService
import os, pathlib, shutil

# optional: clear env that could override
os.environ.pop("QISKIT_IBM_RUNTIME_INSTANCE", None)
os.environ.pop("QISKIT_IBM_INSTANCE", None)
os.environ.pop("QISKIT_IBM_CHANNEL", None)
os.environ.pop("QISKIT_IBM_TOKEN", None)

# nuke previously saved account (in case it points to IBM Cloud/CRN)
try:
    QiskitRuntimeService.delete_account()
except Exception:
    pass

# remove on-disk creds file as a hard reset
p = pathlib.Path.home() / ".qiskit" / "qiskit-ibm.json"
if p.exists():
    shutil.move(p, str(p)+".bak")

# save Open plan account with the NEW channel name
QiskitRuntimeService.save_account(
    channel="ibm_quantum_platform",
    token=os.getenv("IBM_QUANTUM_TOKEN") or "BYaJfaQMl3gsJe9gvLTd0mHBQPzTvKz7oQoZZ1zERcib",
    instance="crn:v1:bluemix:public:quantum-computing:us-east:a/4346284dc2594124bf0bbcf48403a2ae:0b351bdb-bd54-45ee-9543-df7f46b075af::",
    set_as_default=True,
    overwrite=True,
)

svc = QiskitRuntimeService()
print([b.name for b in svc.backends()][:8])  # sanity check, should list devices
