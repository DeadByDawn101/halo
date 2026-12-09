"""Halo Competition (ft-gemma) — Phase D: Verifiable GRPO RL on v2-LoRA (Modal 1x H100) + Same-Gate 3-Seed Eval."""
import json, math, os, re, time
import modal

app = modal.App("halo-ft-gemma4-e4b-phase-e-grpo-b200")
vol = modal.Volume.from_name("halo-gemma4-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch",
        "transformers>=4.51.0",
        "accelerate",
        "peft>=0.14.0",
        "trl>=0.14.0",
        "datasets",
        "huggingface_hub",
        "safetensors",
        "sentencepiece",
    )
    .env({"HF_HOME": "/vol/hf_cache"})
)

def _strip(text: str) -> str:
    m = re.search(r"```(?:python|json|cedar|sql|bash)?\s*(.*?)```", text, re.S)
    return m.group(1).strip() if m else text.strip()

def _py(out: str, test_code: str) -> bool:
    ns = {}
    try:
        exec(_strip(out), ns, ns)
        exec(test_code, ns, ns)
        return True
    except Exception:
        return False

def _js(out: str, pred) -> bool:
    try:
        return bool(pred(json.loads(_strip(out))))
    except Exception:
        return False

# Strictly DISJOINT GRPO training tasks (zero overlap with held-out HARD_TASKS!)
GRPO_TRAIN_SPECS = [
    ('Output ONLY valid JSON: {"tool":"read_file","path":"README.md","max_lines":100}. No prose.', "json", lambda o: _js(o, lambda d: d == {"tool": "read_file", "path": "README.md", "max_lines": 100})),
    ('Output ONLY valid JSON: {"tool":"run_shell","args":{"cmd":"df -h","timeout":15},"safe":true}. No prose.', "json", lambda o: _js(o, lambda d: d.get("tool") == "run_shell" and isinstance(d.get("args"), dict) and d["args"].get("cmd") == "df -h" and d.get("safe") is True)),
    ('Output ONLY valid JSON: {"status":"ok","count":3,"tags":["sft","grpo"]}. No prose.', "json", lambda o: _js(o, lambda d: d == {"status": "ok", "count": 3, "tags": ["sft", "grpo"]})),
    ('Output ONLY valid JSON: {"tool":"search_code","query":"Gemma4","limit":20}. No prose.', "json", lambda o: _js(o, lambda d: d == {"tool": "search_code", "query": "Gemma4", "limit": 20})),
    ("Write ONLY Python `def fib(n: int) -> int:` returning the nth Fibonacci number (fib(0)=0, fib(1)=1). No markdown.", "py", lambda o: _py(o, "assert fib(0)==0 and fib(1)==1 and fib(10)==55")),
    ("Write ONLY Python `def is_palindrome(s: str) -> bool:` ignoring case and non-alphanumeric chars. No markdown.", "py", lambda o: _py(o, "assert is_palindrome('A man, a plan, a canal: Panama') is True and is_palindrome('hello') is False")),
    ("Write ONLY Python `def flatten(nested: list) -> list:` recursively flattening nested lists. No markdown.", "py", lambda o: _py(o, "assert flatten([1,[2,[3,4]],5])==[1,2,3,4,5] and flatten([])==[]")),
    ("Write ONLY Python `def chunk_list(items: list, size: int) -> list[list]:` splitting items into chunks of length size. No markdown.", "py", lambda o: _py(o, "assert chunk_list([1,2,3,4,5], 2)==[[1,2],[3,4],[5]]")),
    ("Write ONLY Python `def word_freq(text: str) -> dict[str, int]:` returning lowercase word counts. No markdown.", "py", lambda o: _py(o, "assert word_freq('Go go team')=={'go':2,'team':1}")),
    ("Write ONLY Python `def merge_sorted(a: list[int], b: list[int]) -> list[int]:` merging two sorted lists in O(n+m). No markdown.", "py", lambda o: _py(o, "assert merge_sorted([1,3,5],[2,4,6])==[1,2,3,4,5,6]")),
    ("Write a Cedar permit policy with @id(\"admin-write\") allowing principal in Group::\"admins\" for Action::\"Write\" when context.tls_enabled == true.", "cedar", lambda o: all(k in o for k in ("@id", "permit", "admins", "tls_enabled", "when"))),
    ("Write a Cedar forbid policy denying Action::\"Delete\" on any resource when context.env == \"production\" && !context.approved.", "cedar", lambda o: all(k in o for k in ("forbid", "Delete", "production", "when"))),
    ("Write a PostgreSQL query selecting user_id, COUNT(*) AS cnt from events where created_at >= NOW() - INTERVAL '7 days' GROUP BY user_id ORDER BY cnt DESC LIMIT 5.", "sql", lambda o: all(k in o.upper() for k in ("SELECT", "COUNT(", "FROM EVENTS", "GROUP BY", "ORDER BY", "DESC", "LIMIT 5"))),
    ("Write a PostgreSQL query using RANK() OVER (PARTITION BY region ORDER BY revenue DESC) on sales(id, region, revenue).", "sql", lambda o: all(k in o.upper() for k in ("RANK()", "PARTITION BY", "ORDER BY", "DESC", "SALES"))),
    ("A queue processes 800 jobs/s with 50 ms average latency. By Little's Law, what is average concurrency? Reply with the exact integer.", "math", lambda o: bool(re.search(r"\b40\b", o))),
    ("If 4 workers build 4 widgets in 4 minutes, how many minutes for 100 workers to build 100 widgets? Reply with the exact integer.", "math", lambda o: bool(re.search(r"\b4\b", o))),
]

HARD_TASKS = [
    ("C01_CLI_PATCH_JSON", 'Output ONLY valid JSON: {"tool":"apply_patch","path":"src/auth.py","dry_run":false,"checks":["pytest","ruff"]}. No prose.', lambda o: _js(o, lambda d: d.get("tool") == "apply_patch" and d.get("path") == "src/auth.py" and d.get("dry_run") is False and d.get("checks") == ["pytest", "ruff"])),
    ("C02_CLI_SHELL_JSON", 'Output ONLY valid JSON: {"tool":"run_shell","args":{"cmd":"find /var/log -type f -maxdepth 2","timeout":30},"read_only":true}. No prose.', lambda o: _js(o, lambda d: d.get("tool") == "run_shell" and isinstance(d.get("args"), dict) and d["args"].get("timeout") == 30 and d.get("read_only") is True)),
    ("C03_CEDAR_MFA", "Write a Cedar policy with @id(\"sec-ops-read\") permitting principal in Group::\"sec-ops\" for Action::\"Read\" on resource when context.mfa_verified == true && resource.classification == \"confidential\".", lambda o: all(k in o for k in ("@id", "permit", "sec-ops", "mfa_verified", "confidential", "when"))),
    ("C04_CEDAR_FORBID", "Write a Cedar forbid policy blocking any principal where context.ip_blocked == true from Action::\"Write\" on any resource.", lambda o: all(k in o for k in ("forbid", "Action::\"Write\"", "ip_blocked", "when"))),
    ("C05_PY_RATE_LIMIT", "Write ONLY Python `def allow_request(timestamps: list[float], now: float, window: float, limit: int) -> bool:` returning True iff count of t in timestamps with (now - t) < window is < limit. No markdown.", lambda o: _py(o, "assert allow_request([1.0, 2.0, 3.0], 4.0, 5.0, 3) is False and allow_request([1.0, 2.0], 10.0, 5.0, 3) is True")),
    ("C06_PY_LRU_CACHE", "Write ONLY Python `def dedup_preserve_order(items: list) -> list:` preserving first-seen order. No markdown.", lambda o: _py(o, "assert dedup_preserve_order([3,1,2,1,3,4]) == [3,1,2,4] and dedup_preserve_order([]) == []")),
    ("C07_PY_MERKLE_PAIR", "Write ONLY Python `def sha256_pair(a: str, b: str) -> str:` returning hashlib.sha256((a + ':' + b).encode()).hexdigest(). No markdown.", lambda o: _py(o, "import hashlib; assert sha256_pair('x','y') == hashlib.sha256(b'x:y').hexdigest()")),
    ("C08_PY_SAFE_PATH", "Write ONLY Python `def is_safe_subpath(root: str, target: str) -> bool:` using os.path.realpath to return True iff target is inside root. No markdown.", lambda o: _py(o, "assert is_safe_subpath('/tmp', '/tmp/a/b') is True and is_safe_subpath('/tmp', '/etc/passwd') is False")),
    ("C09_PY_LCS", "Write ONLY Python `def lcs_len(a: str, b: str) -> int:` returning longest common subsequence length. No markdown.", lambda o: _py(o, "assert lcs_len('ABCBDAB', 'BDCABA') == 4 and lcs_len('abc', 'def') == 0")),
    ("C10_PY_PRIMES", "Write ONLY Python `def primes_up_to(n: int) -> list[int]:` returning all primes <= n. No markdown.", lambda o: _py(o, "assert primes_up_to(20) == [2,3,5,7,11,13,17,19] and primes_up_to(1) == []")),
    ("C11_RATH_REDIS", "Provide a concise RATH defensive assessment for unauthenticated Redis 6.0 on port 6379 with SLAVEOF enabled. Include sections: Attack Surface, Impact, Remediation, Verification.", lambda o: all(k in o.lower() for k in ("attack surface", "impact", "remediation", "verification")) and ("requirepass" in o.lower() or "acl" in o.lower() or "bind" in o.lower())),
    ("C12_RATH_IAM", "Provide a concise defensive fix for an AWS IAM role with iam:PassRole on Resource '*' and ec2:RunInstances. Include least-privilege Resource scoping and Condition key.", lambda o: ("passrole" in o.lower() and "condition" in o.lower() and "resource" in o.lower())),
    ("C13_SQL_WINDOW", "Write a PostgreSQL query using ROW_NUMBER() OVER (PARTITION BY dept ORDER BY salary DESC) to get the top earner per department from employees(id, dept, salary).", lambda o: all(k in o.upper() for k in ("ROW_NUMBER()", "PARTITION BY", "ORDER BY", "DESC", "EMPLOYEES"))),
    ("C14_SQL_TOP3", "Write a PostgreSQL query returning top 3 customer_id by SUM(amount) AS total_spend from orders in the last 30 days.", lambda o: all(k in o.upper() for k in ("SELECT", "SUM(", "FROM ORDERS", "GROUP BY", "ORDER BY", "DESC", "LIMIT 3"))),
    ("C15_MATH_LITTLE", "A service processes 1500 req/s with 20 ms average latency. Using Little's Law, what is average concurrency? Reply with the exact integer.", lambda o: bool(re.search(r"\b30\b", o))),
    ("C16_MATH_IV", "Annualized IV is 40%. Using 30-day 1-SD = IV * sqrt(30/365), what is the approximate percentage (1 decimal place, e.g. 11.5%)?", lambda o: bool(re.search(r"\b11\.[456]\b", o))),
]

@app.function(
    gpu="H100",
    image=image,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def run_grpo_and_eval(
    base_model: str = "google/gemma-4-E4B-it",
    v2_adapter_dir: str = "/vol/checkpoints/gemma4_e4b_halo_v3_grpo",
    dataset_repo: str = "deadbydawn101/Halo-Comp-Gemma4-E4B-GeminiCLI-Dataset",
    out_hf_repo: str = "deadbydawn101/Halo-Comp-Gemma4-E4B-v4-GRPO-H100",
    max_steps: int = 160,
):
    import torch
    from datasets import Dataset, load_dataset
    from huggingface_hub import HfApi
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    token = os.environ["HF_TOKEN"]
    t0 = time.perf_counter()
    print(f"Starting Phase D Verifiable GRPO on {torch.cuda.get_device_name(0)} | max_steps={max_steps}", flush=True)

    tok = AutoTokenizer.from_pretrained(base_model, token=token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(base_model, token=token, torch_dtype=torch.bfloat16, device_map="auto")
    model = PeftModel.from_pretrained(base, v2_adapter_dir, is_trainable=True)
    model.config.use_cache = False

    # Build GRPO dataset (repeat disjoint specs so 80 steps cover multiple rollouts per task)
    checker_by_prompt = {p: (kind, fn) for p, kind, fn in GRPO_TRAIN_SPECS}
    grpo_rows = [{"prompt": [{"role": "user", "content": p}]} for _ in range(20) for p, _, _ in GRPO_TRAIN_SPECS]
    grpo_ds = Dataset.from_list(grpo_rows)

    def verifiable_reward(prompts, completions, **kwargs):
        rewards = []
        for pr, comp in zip(prompts, completions):
            u = pr[0]["content"] if isinstance(pr, list) else str(pr)
            txt = comp[0]["content"] if isinstance(comp, list) else str(comp)
            kind, fn = checker_by_prompt.get(u, ("other", lambda _: False))
            if fn(txt):
                # Bonus for clean no-fence output on strict JSON/Python tasks
                clean_bonus = 0.2 if (kind in ("json", "py") and "```" not in txt) else 0.0
                rewards.append(1.0 + clean_bonus)
            else:
                rewards.append(0.0)
        return rewards

    out_dir = "/vol/checkpoints/gemma4_e4b_halo_v4_grpo_h100"
    os.makedirs(out_dir, exist_ok=True)
    grpo_args = GRPOConfig(
        output_dir=out_dir,
        max_steps=max_steps,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=2,
        num_generations=4,
        max_completion_length=220,
        learning_rate=3e-6,
        bf16=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=40,
        seed=42,
        report_to="none",
    )
    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        reward_funcs=verifiable_reward,
        args=grpo_args,
        train_dataset=grpo_ds,
    )
    trainer.train()
    train_s = time.perf_counter() - t0
    trainer.save_model(out_dir)
    tok.save_pretrained(out_dir)
    vol.commit()
    print(f"PHASE_D_GRPO_OK in {train_s/60:.2f}m", flush=True)

    api = HfApi(token=token)
    api.create_repo(repo_id=out_hf_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        folder_path=out_dir,
        repo_id=out_hf_repo,
        repo_type="model",
        commit_message="Upload Halo Competition Phase D Gemma-4-E4B-it Verifiable GRPO v3 adapter",
    )

    # Same-gate Phase C eval on v3-GRPO
    model.eval()
    model.config.use_cache = True
    eval80 = load_dataset(dataset_repo, data_files={"eval": "eval.jsonl"}, token=token)["eval"].select(range(80))
    losses = []
    with torch.no_grad():
        for row in eval80:
            txt = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
            if enc["input_ids"].shape[1] < 4:
                continue
            losses.append(float(model(**enc, labels=enc["input_ids"]).loss))
    mean_loss = sum(losses) / max(1, len(losses))
    ppl = math.exp(min(mean_loss, 20.0))

    seeds_res = {}
    for seed in [42, 43, 44]:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        passed = 0
        for tid, prompt, checker in HARD_TASKS:
            chat = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
            inp = tok(chat, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen_ids = model.generate(**inp, max_new_tokens=220, do_sample=True, temperature=0.2, top_p=0.95)
            gen = tok.decode(gen_ids[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            if checker(gen):
                passed += 1
        pct = round(100.0 * passed / len(HARD_TASKS), 2)
        seeds_res[str(seed)] = {"passed": passed, "total": len(HARD_TASKS), "pct": pct}
    mean_pct = round(sum(v["pct"] for v in seeds_res.values()) / len(seeds_res), 2)

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "adapter_repo": out_hf_repo,
        "train_minutes": round(train_s / 60, 2),
        "base_ref": {"held_out_loss": 2.6991, "held_out_ppl": 14.87, "hard16_mean_pct": 64.58},
        "v2_sft_ref": {"held_out_loss": 1.1382, "held_out_ppl": 3.12, "hard16_mean_pct": 62.50},
        "v3_grpo": {"held_out_loss": round(mean_loss, 4), "held_out_ppl": round(ppl, 2), "hard16_seeds": seeds_res, "hard16_mean_pct": mean_pct},
        "delta_vs_base": {
            "held_out_ppl_delta": round(ppl - 14.87, 2),
            "hard16_mean_pct_delta": round(mean_pct - 64.58, 2),
        },
    }
    os.makedirs("/vol/results", exist_ok=True)
    with open("/vol/results/phase_d_grpo_v3.json", "w") as f:
        json.dump(summary, f, indent=2)
    vol.commit()
    return summary

@app.local_entrypoint()
def main():
    res = run_grpo_and_eval.remote()
    out_p = os.path.expanduser("~/Projects/halo-competition/competition/phase_d_grpo_v3.json")
    with open(out_p, "w") as f:
        json.dump(res, f, indent=2)
    print("\n=== PHASE_D_GRPO_COMPLETE ===")
    print(json.dumps(res, indent=2))
