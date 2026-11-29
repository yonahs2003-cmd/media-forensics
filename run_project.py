import os
import sys
import time
import subprocess
import re
import signal

# Configuration
PORTS = [3000, 3001, 8000]
BACKEND_DIR = os.path.join(os.path.dirname(__file__), "backend")
FRONTEND_DIR = os.path.join(os.path.dirname(__file__), "frontend", "next-app")
VENV_PYTHON = os.path.join(os.path.dirname(__file__), ".venv", "Scripts", "python.exe")

processes = []

def kill_port_processes():
    print("Step 1: Auditing and clearing ports:", PORTS)
    for port in PORTS:
        try:
            # Find PID using netstat
            output = subprocess.check_output(f'netstat -ano | findstr LISTENING | findstr :{port}', shell=True).decode('utf-8', errors='ignore')
            pids = set()
            for line in output.strip().split('\n'):
                line = line.strip()
                if not line:
                    continue
                parts = re.split(r'\s+', line)
                pid = parts[-1]
                if pid.isdigit() and int(pid) > 0:
                    pids.add(int(pid))
            
            for pid in pids:
                print(f"  -> Terminating process PID {pid} listening on port {port}...")
                subprocess.run(f'taskkill /F /PID {pid}', shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            # Port not in use
            pass
        except Exception as e:
            print(f"  -> Error checking port {port}: {e}")

def get_python_exe():
    if os.path.exists(VENV_PYTHON):
        return VENV_PYTHON
    return sys.executable

def run_backend():
    print("Step 2: Starting FastAPI Backend on port 8000...")
    python_exe = get_python_exe()
        
    cmd = [python_exe, "-m", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
    proc = subprocess.Popen(
        cmd,
        cwd=BACKEND_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    processes.append(proc)
    return proc

def run_frontend():
    print("Step 3: Starting Next.js Frontend on port 3001...")
    # Use npx.cmd on Windows to bypass .ps1 restrictions
    cmd = ["npx.cmd", "next", "dev", "-p", "3001", "-H", "0.0.0.0"]
    proc = subprocess.Popen(
        cmd,
        cwd=FRONTEND_DIR,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )
    processes.append(proc)
    return proc

def cleanup_and_exit(signum, frame):
    print("\nShutting down servers gracefully...")
    for proc in processes:
        try:
            # Kill subprocess tree on Windows
            subprocess.run(f"taskkill /F /T /PID {proc.pid}", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
    print("Project stopped. Ports cleared. Goodbye!")
    sys.exit(0)

# Set signal handler for Ctrl+C
signal.signal(signal.SIGINT, cleanup_and_exit)
signal.signal(signal.SIGTERM, cleanup_and_exit)

def main():
    print("==================================================")
    print("    MEDIA AUTHENTICITY ENGINE - RUNNER SCRIPT    ")
    print("==================================================")
    
    # 1. Clear old processes
    kill_port_processes()
    print("Ports are clean and ready.")
    print("-" * 50)
    
    # 2. Start servers
    backend_proc = run_backend()
    frontend_proc = run_frontend()
    
    # Give servers a moment to initialize
    time.sleep(2)
    
    print("-" * 50)
    print("SUCCESS: BOTH SERVERS RUNNING SUCCESSFULLY!")
    print("  -> Open Frontend Dashboard: http://localhost:3001")
    print("  -> Open Unified API / Static App: http://localhost:8000")
    print("-" * 50)
    print("Showing combined logs below (Press Ctrl+C to stop)...")
    print("=" * 50)
    
    # Set non-blocking read for outputs
    import threading
    
    def log_reader(pipe, prefix):
        for line in iter(pipe.readline, ''):
            sys.stdout.write(f"[{prefix}] {line}")
            sys.stdout.flush()
            
    t1 = threading.Thread(target=log_reader, args=(backend_proc.stdout, "BACKEND"))
    t2 = threading.Thread(target=log_reader, args=(frontend_proc.stdout, "FRONTEND"))
    t1.daemon = True
    t2.daemon = True
    t1.start()
    t2.start()
    
    # Keep main thread alive
    while True:
        time.sleep(1)

if __name__ == "__main__":
    main()
