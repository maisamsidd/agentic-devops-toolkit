import getpass
import json
import sys
import paramiko
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# ------------------------------------------------------------------
# REMOTE SERVER & SSH CONFIGURATION
# ------------------------------------------------------------------
REMOTE_USER = "root"
REMOTE_HOST = "172.0.0.1"  # Replace with target IP/hostname
REMOTE_PASSWORD = ""          # Prompted securely at startup

def run_remote_cmd(command: list[str], timeout: int = 15) -> tuple[int, str, str]:
    """Helper to run a command on the remote host over SSH using Paramiko with password auth."""
    cmd_str = " ".join(command)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        client.connect(
            hostname=REMOTE_HOST,
            username=REMOTE_USER,
            password=REMOTE_PASSWORD,
            allow_agent=False,     # Disable reading keys from local ssh-agent
            look_for_keys=False,   # Disable searching ~/.ssh for local private keys
            timeout=timeout
        )
        stdin, stdout, stderr = client.exec_command(cmd_str, timeout=timeout)
        
        out_text = stdout.read().decode('utf-8').strip()
        err_text = stderr.read().decode('utf-8').strip()
        exit_code = stdout.channel.recv_exit_status()
        
        client.close()
        return exit_code, out_text, err_text
    except Exception as e:
        return 1, "", str(e)

# ------------------------------------------------------------------
# 1. LLM CONFIGURATION
# ------------------------------------------------------------------
llm = ChatOllama(
    model="llama3.2",
    temperature=0,
    num_ctx=4096,
)

# ------------------------------------------------------------------
# 2. REMOTE TOOLS DEFINITION
# ------------------------------------------------------------------
@tool
def get_remote_pods() -> str:
    """Lists all pods in the Kubernetes cluster across all namespaces on the remote server using kubectl or microk8s kubectl."""
    code, out, err = run_remote_cmd(["kubectl", "get", "pods", "-A"])
    if code != 0 and "not found" in err.lower():
        code, out, err = run_remote_cmd(["microk8s", "kubectl", "get", "pods", "-A"])
    
    if code == 0:
        return out if out else "No pods found in any namespace on the remote server."
    return f"Error querying remote pods: {err}"


@tool
def get_remote_docker_containers() -> str:
    """Lists all currently running Docker containers on the remote host using clean JSON formatting."""
    fmt = '{"id": "{{.ID}}", "name": "{{.Names}}", "image": "{{.Image}}", "status": "{{.Status}}"}'
    code, out, err = run_remote_cmd(["docker", "ps", "--format", f"'{fmt}'"])
    
    if code != 0:
        return f"Remote Docker command error: {err}"
    
    raw_lines = [line for line in out.split("\n") if line.strip()]
    if not raw_lines:
        return "No active Docker containers running on the remote server."

    containers = []
    for line in raw_lines:
        try:
            clean_line = line.strip("'")
            data = json.loads(clean_line)
            containers.append(f"- Name: {data['name']} | ID: {data['id']} | Image: {data['image']} | Status: {data['status']}")
        except json.JSONDecodeError:
            containers.append(f"- Raw entry: {line}")

    return f"Total Remote Running Containers: {len(containers)}\n" + "\n".join(containers)


@tool
def remove_remote_docker_container(container_identifier: str) -> str:
    """Stops and removes a specified Docker container on the remote host by its ID or Name.
    
    Args:
        container_identifier: The container ID (e.g., '0c7727b4f4f7') or Name (e.g., 'pgadminqbs').
    """
    clean_id = container_identifier.strip()
    if not clean_id:
        return "Error: No container ID or Name provided."

    code, out, err = run_remote_cmd(["docker", "rm", "-f", clean_id], timeout=20)
    if code == 0:
        return f"Successfully stopped and removed remote container: {clean_id}"
    return f"Failed to remove remote container '{clean_id}'. Output: {err}"

# ------------------------------------------------------------------
# 3. AGENT INITIALIZATION
# ------------------------------------------------------------------
SYSTEM_PROMPT = """You are a DevOps assistant connected to a remote server over SSH.
CRITICAL RULE: Always query current state using tools. Base your final answer EXCLUSIVELY on the LATEST tool output provided in this turn.

Rules:
1. When asked about running pods, deployments, or containers on the remote host, ALWAYS call the appropriate tool first. Never guess or hallucinate resource names.
2. When asked to delete or remove a container, use `remove_remote_docker_container`.
3. Answer strictly based on tool output. If SSH authentication fails or permissions are denied, state it clearly.
4. Highlight unhealthy states (e.g., CrashLoopBackOff, Error, Exited, high restart counts).
5. Format resource listings concisely using bullet points or clean markdown tables."""

tools = [get_remote_pods, get_remote_docker_containers, remove_remote_docker_container]

agent = create_react_agent(
    model=llm,
    tools=tools
)

# ------------------------------------------------------------------
# 4. INTERACTIVE REPL LOOP
# ------------------------------------------------------------------
def run():
    global REMOTE_PASSWORD
    print("=" * 60)
    print(f" Local DevOps Agent Target: {REMOTE_USER}@{REMOTE_HOST}")
    print("=" * 60)
    
    # Prompt for password securely at runtime
    REMOTE_PASSWORD = getpass.getpass(prompt=f"Enter SSH password for {REMOTE_USER}@{REMOTE_HOST}: ")

    print("\nTesting remote SSH connection...")
    code, out, err = run_remote_cmd(["echo", "SSH Connection Verified"])
    if code != 0:
        print(f"[Fatal SSH Error]: Could not authenticate. Details: {err}")
        sys.exit(1)
    
    print(f"Status: {out}")
    print("Agent Activated. Type 'exit' or 'quit' to terminate.\n")

    while True:
        try:
            user_input = input("\n[Remote DevOps Agent] Ask a question > ").strip()
            
            if not user_input:
                continue
            
            if user_input.lower() in ["exit", "quit"]:
                print("Shutting down agent session...")
                sys.exit(0)

            print("\nProcessing request...")
            
            messages = [
                ("system", SYSTEM_PROMPT),
                ("user", user_input)
            ]
            
            response = agent.invoke({"messages": messages})
            
            final_message = response["messages"][-1].content
            print("\n" + "=" * 40)
            print(final_message)
            print("=" * 40)

        except (KeyboardInterrupt, EOFError):
            print("\nSession ended.")
            break
        except Exception as e:
            print(f"\n[Error]: {str(e)}")

if __name__ == "__main__":
    run()