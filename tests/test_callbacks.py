# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import os
import shutil
from unittest.mock import call, patch

import torch
from datasets import load_dataset
from safetensors import safe_open
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
    Trainer,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from trl import BEMACallback, LogCompletionsCallback

from .testing_utils import TrlTestCase, require_comet, require_wandb


class TestLogCompletionsCallback(TrlTestCase):
    def setup_method(self):
        self.model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        self.tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        # `Trainer` realigns the configs at train time, so mirror the pad token as the TRL trainers do at init.
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only")
        dataset["train"] = dataset["train"].select(range(8))

        def tokenize_function(examples):
            out = self.tokenizer(examples["prompt"], padding="max_length", max_length=16, truncation=True)
            out["labels"] = out["input_ids"].copy()
            return out

        self.dataset = dataset.map(tokenize_function, batched=True)

        self.generation_config = GenerationConfig(max_length=32)

    @require_wandb
    def test_basic_wandb(self, monkeypatch):
        import wandb

        monkeypatch.setenv("WANDB_MODE", "offline")
        monkeypatch.setenv("WANDB_DIR", self.tmp_dir)
        training_args = TrainingArguments(
            output_dir=self.tmp_dir,
            eval_strategy="steps",
            eval_steps=2,  # evaluate every 2 steps
            per_device_train_batch_size=2,  # 8 samples in total so 4 batches of 2 per epoch
            per_device_eval_batch_size=2,
            report_to="wandb",
        )
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.dataset["train"],
            eval_dataset=self.dataset["test"],
            processing_class=self.tokenizer,
        )
        completions_callback = LogCompletionsCallback(trainer, self.generation_config, num_prompts=2)
        trainer.add_callback(completions_callback)
        trainer.train()

        # Get the current run
        completions_path = wandb.run.summary.completions["path"]
        json_path = os.path.join(wandb.run.dir, completions_path)
        with open(json_path, encoding="utf-8") as f:
            completions = json.load(f)

        # Check that the columns are correct
        assert "step" in completions["columns"]
        assert "prompt" in completions["columns"]
        assert "completion" in completions["columns"]

        # Check that the prompt is in the log
        assert self.dataset["test"][0]["prompt"] in completions["data"][0]

    @require_comet
    def test_basic_comet(self):
        import comet_ml

        training_args = TrainingArguments(
            output_dir=self.tmp_dir,
            eval_strategy="steps",
            eval_steps=2,  # evaluate every 2 steps
            per_device_train_batch_size=2,  # 8 samples in total so 4 batches of 2 per epoch
            per_device_eval_batch_size=2,
            report_to="comet_ml",
        )
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.dataset["train"],
            eval_dataset=self.dataset["test"],
            processing_class=self.tokenizer,
        )
        completions_callback = LogCompletionsCallback(trainer, self.generation_config, num_prompts=2)
        trainer.add_callback(completions_callback)
        trainer.train()

        # close experiment to make sure all pending data are flushed
        experiment = comet_ml.get_running_experiment()
        assert experiment is not None
        experiment.end()

        # get experiment assets and check that all required tables was logged
        steps = len(self.dataset["train"]) + len(self.dataset["test"])
        tables_logged = int(steps / 2) + 1  # +1 to include zero step

        api_experiment = comet_ml.APIExperiment(previous_experiment=experiment.id)
        tables = api_experiment.get_asset_list("dataframe")
        assert tables is not None
        assert len(tables) == tables_logged
        assert all(table["fileName"] == "completions.csv" for table in tables)


class TestBEMACallback(TrlTestCase):
    def setup_method(self):
        self.model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        self.tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        # `Trainer` realigns the configs at train time, so mirror the pad token as the TRL trainers do at init.
        self.model.config.pad_token_id = self.tokenizer.pad_token_id
        dataset = load_dataset("trl-internal-testing/zen", "standard_language_modeling")

        def tokenize_function(examples, tokenizer):
            out = tokenizer(examples["text"], padding="max_length", max_length=17)
            out["labels"] = out["input_ids"].copy()
            return out

        self.dataset = dataset.map(
            tokenize_function, fn_kwargs={"tokenizer": self.tokenizer}, remove_columns=["text"], batched=True
        )

    def test_model_saved(self):
        """Test that BEMACallback saves the BEMA model."""
        training_args = TrainingArguments(output_dir=self.tmp_dir, report_to="none")
        bema_callback = BEMACallback(update_freq=2)
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.dataset["train"],
            processing_class=self.tokenizer,
            callbacks=[bema_callback],
        )
        trainer.train()

        # Check that the BEMA model was saved and can be loaded
        bema_path = os.path.join(self.tmp_dir, "bema")
        assert os.path.isdir(bema_path), "BEMA directory was not created"
        AutoModelForCausalLM.from_pretrained(bema_path)

    def _make_trainer(self, model, **kwargs):
        training_args = TrainingArguments(max_steps=4, save_steps=2, report_to="none", **kwargs)
        bema_callback = BEMACallback(update_freq=1, update_after=1)
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=self.dataset["train"],
            processing_class=self.tokenizer,
            callbacks=[bema_callback],
        )
        return trainer, bema_callback

    def _new_model(self):
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        model.config.pad_token_id = self.tokenizer.pad_token_id
        return model

    def test_resume_restores_bema_state(self):
        """A resumed run continues from the BEMA state of its checkpoint, so its BEMA model matches the uninterrupted
        run's."""
        trainer, bema_callback = self._make_trainer(self.model, output_dir=self.tmp_dir)
        trainer.train()
        uninterrupted = {n: param.clone() for n, param in bema_callback.running_model.named_parameters()}

        resumed_trainer, resumed_callback = self._make_trainer(self._new_model(), output_dir=self.tmp_dir)
        resumed_trainer.train(resume_from_checkpoint=os.path.join(self.tmp_dir, "checkpoint-2"))
        for n, param in uninterrupted.items():
            torch.testing.assert_close(
                resumed_callback.running_model.get_parameter(n), param, msg=f"BEMA parameter {n} differs."
            )
        with safe_open(os.path.join(self.tmp_dir, "checkpoint-2", "bema_state.safetensors"), framework="pt") as f:
            assert f.metadata()["global_step"] == "2"

    def test_resume_from_checkpoint_outside_output_dir(self):
        """A checkpoint outside `output_dir`, set as `resume_from_checkpoint`, gives the resumed run its BEMA state."""
        trainer, bema_callback = self._make_trainer(self.model, output_dir=os.path.join(self.tmp_dir, "first"))
        trainer.train()
        uninterrupted = {n: param.clone() for n, param in bema_callback.running_model.named_parameters()}

        checkpoint = os.path.join(self.tmp_dir, "moved", "checkpoint-2")
        shutil.copytree(os.path.join(self.tmp_dir, "first", "checkpoint-2"), checkpoint)
        resumed_trainer, resumed_callback = self._make_trainer(
            self._new_model(), output_dir=os.path.join(self.tmp_dir, "second"), resume_from_checkpoint=checkpoint
        )
        resumed_trainer.train(resume_from_checkpoint=checkpoint)
        for n, param in uninterrupted.items():
            torch.testing.assert_close(
                resumed_callback.running_model.get_parameter(n), param, msg=f"BEMA parameter {n} differs."
            )

    def test_resume_refuses_state_of_another_step(self, caplog):
        """A BEMA state saved at another step than the resumed one stays unused: BEMA restarts from the resumed
        weights."""
        trainer, _ = self._make_trainer(self.model, output_dir=self.tmp_dir)
        trainer.train()
        # The checkpoint folder holds the BEMA state of a later step, as a Hub folder pushed at every save can
        checkpoint = os.path.join(self.tmp_dir, "checkpoint-2")
        shutil.copy(os.path.join(self.tmp_dir, "checkpoint-4", "bema_state.safetensors"), checkpoint)

        resumed_trainer, resumed_callback = self._make_trainer(self._new_model(), output_dir=self.tmp_dir)
        with caplog.at_level(logging.WARNING, logger="trl.trainer.callbacks"):
            resumed_trainer.train(resume_from_checkpoint=checkpoint)
        assert "belongs to step 4" in caplog.text
        resumed_weights = AutoModelForCausalLM.from_pretrained(checkpoint)
        for name, theta0 in zip(resumed_callback.param_names, resumed_callback.theta0_params, strict=True):
            torch.testing.assert_close(theta0, resumed_weights.get_parameter(name), msg=f"θ₀ of {name} differs.")

    def test_trial_checkpoint_folder(self):
        """Under `hyperparameter_search`, a trial saves its checkpoints in a run folder named after the trial."""
        training_args = TrainingArguments(output_dir=self.tmp_dir, report_to="none")
        bema_callback = BEMACallback()
        state = TrainerState(is_hyper_param_search=True, trial_name="trial-0")
        bema_callback.on_train_begin(training_args, state, TrainerControl(), model=self.model)
        checkpoint = os.path.join(self.tmp_dir, "trial-0", "checkpoint-2")
        os.makedirs(checkpoint)
        state.global_step = 2
        bema_callback.on_save(training_args, state, TrainerControl())
        assert os.path.isfile(os.path.join(checkpoint, "bema_state.safetensors"))

    def test_trial_without_name(self, caplog):
        """The run folder of a trial without a name is unknown to the callback: it warns and saves no BEMA state, not
        even in a checkpoint folder of `output_dir`."""
        training_args = TrainingArguments(output_dir=self.tmp_dir, report_to="none")
        bema_callback = BEMACallback()
        state = TrainerState(is_hyper_param_search=True)
        with caplog.at_level(logging.WARNING, logger="trl.trainer.callbacks"):
            bema_callback.on_train_begin(training_args, state, TrainerControl(), model=self.model)
        assert "hp_name" in caplog.text
        checkpoint = os.path.join(self.tmp_dir, "checkpoint-2")  # a checkpoint of another run
        os.makedirs(checkpoint)
        state.global_step = 2
        bema_callback.on_save(training_args, state, TrainerControl())
        assert not os.path.exists(os.path.join(checkpoint, "bema_state.safetensors"))

    def test_missing_checkpoint_folder(self, caplog):
        """Without a checkpoint folder, the callback warns and saves no BEMA state."""
        training_args = TrainingArguments(output_dir=self.tmp_dir, report_to="none")
        bema_callback = BEMACallback()
        state = TrainerState()
        bema_callback.on_train_begin(training_args, state, TrainerControl(), model=self.model)
        state.global_step = 2
        with caplog.at_level(logging.WARNING, logger="trl.trainer.callbacks"):
            bema_callback.on_save(training_args, state, TrainerControl())
        assert "not found" in caplog.text
        assert not os.path.exists(os.path.join(self.tmp_dir, "checkpoint-2"))

    def test_state_in_checkpoint_before_push(self):
        """The Trainer pushes a checkpoint to the Hub before `on_save`, so the BEMA state is in the checkpoint folder
        from `on_push_begin` on."""
        training_args = TrainingArguments(output_dir=self.tmp_dir, hub_strategy="checkpoint", report_to="none")
        bema_callback = BEMACallback()
        state = TrainerState()
        bema_callback.on_train_begin(training_args, state, TrainerControl(), model=self.model)
        checkpoint = os.path.join(self.tmp_dir, "checkpoint-2")
        os.makedirs(checkpoint)
        state.global_step = 2
        bema_callback.on_push_begin(training_args, state, TrainerControl())
        with safe_open(os.path.join(checkpoint, "bema_state.safetensors"), framework="pt") as f:
            assert f.metadata()["global_step"] == "2"

    def test_update_frequency_0(self):
        """Test that BEMA callback respects the update frequency."""
        training_args = TrainingArguments(output_dir=self.tmp_dir, report_to="none")
        bema_callback = BEMACallback(update_freq=2)

        with patch.object(bema_callback, "_update_bema_weights") as mock_update:
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=self.dataset["train"],
                processing_class=self.tokenizer,
                callbacks=[bema_callback],
            )

            trainer.train()

            # Total 9 steps (17 samples, batch size 8, 3 epochs).
            # BEMA starts after step 0 and updates every 2 steps → updates at 2, 4, 5, 8
            assert mock_update.call_args_list == [call(2), call(4), call(6), call(8)]

    def test_update_frequency_1(self):
        """Test that BEMA callback respects the update frequency."""
        training_args = TrainingArguments(output_dir=self.tmp_dir, report_to="none")
        bema_callback = BEMACallback(update_freq=3)

        with patch.object(bema_callback, "_update_bema_weights") as mock_update:
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=self.dataset["train"],
                processing_class=self.tokenizer,
                callbacks=[bema_callback],
            )

            trainer.train()

            # Total 9 steps (17 samples, batch size 8, 3 epochs).
            # BEMA starts after step 0 and updates every 3 steps → updates at 3, 6, 9
            assert mock_update.call_args_list == [call(3), call(6), call(9)]

    def test_update_frequency_2(self):
        """Test that BEMA callback respects the update frequency."""
        training_args = TrainingArguments(output_dir=self.tmp_dir, report_to="none")
        bema_callback = BEMACallback(update_freq=2, update_after=3)

        with patch.object(bema_callback, "_update_bema_weights") as mock_update:
            trainer = Trainer(
                model=self.model,
                args=training_args,
                train_dataset=self.dataset["train"],
                processing_class=self.tokenizer,
                callbacks=[bema_callback],
            )

            trainer.train()

            # Total 9 steps (17 samples, batch size 8, 3 epochs).
            # BEMA starts after step 3 and updates every 2 steps → updates at 5, 7, 9
            assert mock_update.call_args_list == [call(5), call(7), call(9)]

    def test_bias_power_zero(self):
        """Test that BEMACallback works with bias_power=0.0 (maximum, undecayed bias-correction)."""
        training_args = TrainingArguments(output_dir=self.tmp_dir, report_to="none")
        bema_callback = BEMACallback(update_freq=2, bias_power=0.0)
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.dataset["train"],
            processing_class=self.tokenizer,
            callbacks=[bema_callback],
        )
        trainer.train()

    def test_no_ema(self):
        """Test that BEMACallback works without EMA updates."""
        training_args = TrainingArguments(output_dir=self.tmp_dir, report_to="none")
        bema_callback = BEMACallback(update_freq=2, ema_power=0.0)
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.dataset["train"],
            processing_class=self.tokenizer,
            callbacks=[bema_callback],
        )
        trainer.train()

    def test_frozen_parameters(self):
        """Test that BEMACallback works when some parameters are frozen."""
        self.model.model.embed_tokens.weight.requires_grad_(False)
        training_args = TrainingArguments(output_dir=self.tmp_dir, report_to="none")
        bema_callback = BEMACallback(update_freq=2)
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.dataset["train"],
            processing_class=self.tokenizer,
            callbacks=[bema_callback],
        )
        trainer.train()

        # Check that the frozen parameters are left unchanged in the BEMA model
        bema_model = AutoModelForCausalLM.from_pretrained(os.path.join(self.tmp_dir, "bema"))
        frozen_weight = self.model.model.embed_tokens.weight.to(bema_model.device, bema_model.dtype)
        assert torch.equal(bema_model.model.embed_tokens.weight, frozen_weight)
