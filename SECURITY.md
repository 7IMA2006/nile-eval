# Security and supply-chain scope

Core evaluation uses Python standard library only. Optional experiment requires numpy/scikit-learn; no pickle or executable serialized model is loaded. Filesystem paths are trusted operator inputs. Use synthetic reproductions for bug reports and do not commit private labels, predictions or credentials. Hashes are not signatures; an attacker controlling all inputs can fabricate internally consistent evidence.

The artifact verifier caps each JSON file at 20 MB and evaluator caps rows/bootstrap work. These do not prevent every memory or CPU denial of service, especially malicious nested JSON. There is no network service, tenant isolation or deployment authority. Accuracy policy pass is not a security audit or permission to release a model.

CI runs with read-only repository permissions, commit-pinned actions and a separate nonroot, network-disabled/read-only container demo. Mutable Python base images and optional/test/build package ranges need ongoing maintenance. No clean vulnerability scan is claimed; scanner/toolchain availability and advisories are not the same as runtime safety. Independent security review, signed releases and fully locked multi-platform environments remain open work.
