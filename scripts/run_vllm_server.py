from cs336_alignment import vllm_utils
import logging, json

if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(module)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )
    logging.info("Starting evaluation of baseline model using vLLM server...")
    server = vllm_utils.VLLMServer(model_id="allenai/OLMo-2-0425-1B",
                                    gpu=0,
                                    gpu_memory_utilization=0.8)
    
    logging.info("Starting vLLM server...")
    server.start()
    logging.info("vLLM server started successfully.")

    #hanging wait for questions and answers
    try:
        while True:
            pass
    except KeyboardInterrupt:
        logging.info("Received keyboard interrupt, stopping vLLM server...")
        server.stop()