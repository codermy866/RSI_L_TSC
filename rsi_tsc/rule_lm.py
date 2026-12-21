"""Optional local LoRA ranker over the ten safe workflow IDs. No patient text."""

import json

import torch


class RuleLM:
    def __init__(self, path):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            path, local_files_only=True, torch_dtype="auto"
        )
        self.net = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=8,
                lora_alpha=16,
                target_modules=["q_proj", "v_proj"],
            ),
        )
        self.net.to("cuda" if torch.cuda.is_available() else "cpu")
        self.net.eval()
        self.opt = torch.optim.AdamW(
            [p for p in self.net.parameters() if p.requires_grad], lr=2e-5
        )
        self.tokenizer = tokenizer
        digits = [tokenizer.encode(str(i), add_special_tokens=False) for i in range(10)]
        if any(len(d) != 1 for d in digits) or len({d[0] for d in digits}) != 10:
            raise ValueError("Ranker requires distinct single-token digits")
        self.ids = [d[0] for d in digits]

    def logits(self, gains):
        prompt = (
            "Choose a workflow maximizing transfer gain. IDs 0/1/2 replace final call, "
            "3/4/5 replan penultimate call, 6/7/8 continue after STOP. Each triple "
            "targets clinical/colposcopy/OCT. ID 9 stops before final call. "
            "Discovery gains by ID: "
            + json.dumps(gains.round(5).tolist())
            + "\nBest ID:"
        )
        tokens = self.tokenizer(prompt, return_tensors="pt")["input_ids"].to(
            self.net.device
        )
        return (
            self.net(input_ids=tokens, use_cache=False).logits[0, -1, self.ids].float()
        )

    def update(self, gains, scores):
        if len(set(scores.values())) < 2:
            return False
        logits = self.logits(gains)
        margin = (
            logits[max(scores, key=scores.get)] - logits[min(scores, key=scores.get)]
        )
        self.opt.zero_grad()
        torch.nn.functional.softplus(-margin).backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.opt.step()
        return True
