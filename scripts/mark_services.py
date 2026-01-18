import os
os.makedirs("artifacts", exist_ok=True)
with open("artifacts/services_running.txt", "w") as f:
    f.write("services started\n")
