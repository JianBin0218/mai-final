from hashlib import sha256
import json,os
from pathlib import Path
import subprocess
spec=json.loads(Path(__file__).with_name("admission.json").read_text())
p=Path(spec["path"]);assert sha256(p.read_bytes()).hexdigest()==spec["sha256"]
subprocess.run(["bash",str(p),"5","phi4_text","17","scope_grade","cert_transfer"],
               env=dict(os.environ,EVENT_SHARED_MIN_FREE_MIB="34816"),check=True)
