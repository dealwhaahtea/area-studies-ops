IMAGE_NAME = zh-mlops-evaluator

build:
	docker build -t $(IMAGE_NAME) .

# Пример: make card REPO=Qwen/Qwen2.5-1.5B-Instruct
card:
	docker run --rm \
		-v $(PWD)/catalog:/app/catalog \
		-v $(HOME)/.cache/huggingface:/root/.cache/huggingface \
		$(IMAGE_NAME) python scripts/build_card.py --repo $(REPO)

# Пример: make eval BASE=Qwen/Qwen2.5-1.5B-Instruct GGUF_REPO=Qwen/Qwen2.5-1.5B-Instruct-GGUF FILE=qwen2.5-1.5b-instruct-q4_k_m.gguf
eval:
	docker run --rm \
                --cpus="1.5" \
                --memory="2.2g" \
                --memory-swap="4.5g" \
		-v $(PWD)/catalog:/app/catalog \
		-v $(PWD)/reports:/app/reports \
		-v $(PWD)/benchmarks:/app/benchmarks \
		-v $(HOME)/.cache/huggingface:/root/.cache/huggingface \
		$(IMAGE_NAME) python scripts/eval_model.py \
			--base $(BASE) \
			--gguf-repo $(GGUF_REPO) \
			--file $(FILE) \
			--ctx 4096
