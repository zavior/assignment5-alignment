from cs336_alignment import vllm_utils, drgrpo_grader
import logging, json

if __name__ == "__main__":
    logging.basicConfig(
        format="%(asctime)s - %(module)s - %(levelname)s - %(message)s",
        level=logging.INFO,
    )
    logging.info("Starting evaluation of baseline model using vLLM server...")
    server = vllm_utils.VLLMServer(model_id="allenai/OLMo-2-0425-1B",
                                    gpu=0,
                                    gpu_memory_utilization=0.8,
                                    launch_server=False)  # Set launch_server to False to avoid starting a new server
    
    server.start()
    logging.info("vLLM server started successfully.")

    sampling_params = {
        "temperature": 1.0,
        "max_tokens": 512,
        "n": 1,
        "seed": 42
    }

    for prompt_template_type, grader in [("question_only", drgrpo_grader.question_only_reward_fn), 
                                        ("r1_zero", drgrpo_grader.r1_zero_reward_fn), 
                                        ("r1_zero_three_shot_gsm8k", drgrpo_grader.r1_zero_reward_fn)]:
        logging.info(f"Evaluating prompt template: {prompt_template_type}")
        with open(f"cs336_alignment/prompts/{prompt_template_type}.prompt", "r") as f:
            prompt_template = f.read()
        questions, answers, prompts = [], [], []
        with open(f"data/gsm8k/train.jsonl", "r") as f:
            for i, line in enumerate(f):
                # if i >= 10:  # Limit to first 10 samples for demonstration
                #     break
                data = json.loads(line)
                question = data["question"]
                answer = data["answer"]
                full_prompt = prompt_template.replace("{question}", question)
                questions.append(question)
                answers.append(answer)
                prompts.append(full_prompt)

        logging.info(f"Generated {len(questions)} prompts for template {prompt_template_type}.")
        responses = server.generate_completions(prompts, sampling_params = sampling_params, batch_size = 256)

        logging.info(f"Generated {len(responses)} responses for template {prompt_template_type}.")

        with open(f"results/baseline_{prompt_template_type}_responses.jsonl", "w") as f:
            for question, answer, resp in zip(questions, answers, responses):
                # print(f"Question: {question}\nAnswer: {answer}\nResponse: {resp.text}\n")
                reward = grader(resp.text, answer)
                json.dump({"question": question, "answer": answer, "response": resp.text, "reward": reward}, f)
                f.write("\n")
