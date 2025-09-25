import argparse
from sglang.test.test_utils import is_in_ci
from sglang.utils import (
    launch_server_cmd,
    wait_for_server,
    print_highlight,
    terminate_process,
)


def main():
    parser = argparse.ArgumentParser(
        description="The information about data, models and methods"
    )
    parser.add_argument("--model_path", type=str, default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    model_path = args.model_path
    port = args.port
    cmd = f"""python3 -m sglang.launch_server \
            --model-path  {model_path} \
            --host 0.0.0.0 \
            --port {port} \
            --tp-size  2 \
            --mem-fraction-static 0.9 \
            --trust-remote-code
        """
    server_process, port = launch_server_cmd(cmd, port=port)

    try:
        wait_for_server(f"http://localhost:{port}")
        print(f"Server started on http://localhost:{port}")
        input("Press Enter to terminate the server...\n")  # 或其他阻塞方式等待
    finally:
        terminate_process(server_process)
        print("Server terminated.")


if __name__ == "__main__":
    main()
