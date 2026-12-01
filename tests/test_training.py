"""Dependency-free formal-launcher contracts; all fixtures are synthetic."""
import ast
import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ultrafast_wan import training as t


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.config = json.loads((ROOT / "configs/train/formal_dmd2.json").read_text())
        self.write("configs/train/formal_dmd2.json", self.config)
        self.env = {"PROJECT_ROOT": str(self.root), "UF_PYTHON": "/not-installed/python",
                    "UF_FASTVIDEO_DIR": str(self.root / "third_party/FastVideo")}
        self.addCleanup(mock.patch.stopall)

    def write(self, name, value):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value) if not isinstance(value, str) else value)
        return p

    def entry(self, path, **extra):
        return {"path": str(path.relative_to(self.root)), "sha256": t.sha256(path), **extra}

    def invoke(self, args):
        out = io.StringIO()
        with mock.patch.dict(os.environ, self.env, clear=True), contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = t.main(args)
        return code, out.getvalue()

    def data_fixture(self):
        model = self.write("configs/wan_converted_assets.json", {"test_fixture": True})
        prompts = self.write("data/protocol/formal-v1/train.txt", "\n".join("p%d" % i for i in range(10)))
        dev = self.write("data/protocol/formal-v1/dev_validation.json", {"data": [{"caption": "dev"}]})
        dev_text = self.write("data/protocol/formal-v1/dev.txt", "dev\n")
        manifest = self.write("data/protocol/formal-v1/manifest.json", {
            "schema_version": 1, "status": "frozen", "dataset_version": "formal-v1",
            "splits": {"train": {"count": 10,"prompts":self.entry(prompts)},
                       "dev": {"count": 1,"prompts":self.entry(dev_text),"validation_json": self.entry(dev)}}})
        parquet = self.write("artifacts/data/formal-v1/train/a.parquet", "synthetic-bytes-not-a-real-parquet")
        audit = self.write("artifacts/data/formal-v1/train/reader-audit.json",
             {"status":"passed","row_count":10,"dtype_counts":{"float32":10},"data_root_unchanged":True,
              "parquet_files":[self.entry(parquet,rows=10)],
              "trainer_reader":{"real_batches_read":1,"batch_shape":[1,512,4096],"batch_dtype":"torch.float32",
              "mask_shape":[1,512],"values_bitwise_equal_to_decoded_row":True,
              "cpu_world_rank_adapter":{"world_size":1,"sp_world_size":1,"rank":0}}})
        receipt = {"schema_version": 1, "status": "passed", "asset_variant": "native-conversion-v1",
                   "split":"train", "data_root": "artifacts/data/formal-v1/train", "model_manifest": self.entry(model),
                   "dataset_manifest": self.entry(manifest), "prompts": self.entry(prompts, count=10),
                   "parquet_files": [self.entry(parquet, size=parquet.stat().st_size, rows=10)],
                   "validation": self.entry(audit, status="passed", cpu_adapter=True),
                   "embedding_shape": [512, 4096], "dtype": "float32"}
        receipt_path = self.write("artifacts/data/formal-v1/train/embeddings-receipt.json", receipt)
        protocol = {"dataset_version": "formal-v1", "dataset_manifest": self.entry(manifest)}
        return receipt, receipt_path, protocol, parquet

    def checkpoint(self, step):
        path = self.root / ("runs/formal/test/checkpoint-%d" % step)
        config = copy.deepcopy(self.config)
        for role in config["models"]:
            config["models"][role]["init_from"] = str(self.root / "artifacts/models/Wan2.1-T2V-1.3B-Diffusers")
        self.write(str((path / "metadata.json").relative_to(self.root)),
                   {"step": step, "weights_only": False, "config": config})
        for name in ["dcp/.metadata", "dcp/__0_0.distcp"] + ["rng_state_rank%d.pt" % r for r in range(4)]:
            self.write(str((path / name).relative_to(self.root)), "fixture")
        self.write(str((path / ".complete").relative_to(self.root)), "complete\n")
        return path

    def test_default_dryrun_has_no_writes_or_subprocesses(self):
        before = sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*"))
        with mock.patch.object(t.subprocess, "Popen", side_effect=AssertionError("no processes")), \
             mock.patch.object(t.subprocess, "run", side_effect=AssertionError("no GPU or Git")):
            code, output = self.invoke([])
        self.assertEqual(code, 0, output)
        self.assertIn('"generator_updates_from_zero": 800', output)
        self.assertIn("--nproc_per_node=4", output)
        self.assertIn("pending_missing", output)
        self.assertEqual(before, sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*")))

    def test_pending_budget_plans_but_execute_stops_before_process(self):
        self.write("configs/formal_training_protocol.json", {"schema_version":1,"status":"draft","budget":{"status":"pending"}})
        code, output = self.invoke([])
        self.assertEqual(code, 0)
        self.assertIn('"budget_status": "pending"', output)
        with mock.patch.object(t.subprocess, "run", side_effect=AssertionError("no processes")):
            code, output = self.invoke(["--execute", "--run-dir", "runs/formal/test"])
        self.assertEqual(code, 2)
        self.assertIn("draft is plan-only", output)
        self.assertFalse((self.root / "runs").exists())

    def test_resume_command_uses_total_target_and_full_state_option(self):
        cp = self.root / "runs/formal/test/checkpoint-200"
        code, output = self.invoke(["--run-dir","runs/formal/test","--resume-from",str(cp),"--steps","4000"])
        self.assertEqual(code, 0, output)
        self.assertIn("--training.checkpoint.resume_from_checkpoint", output)
        self.assertIn("resume-200-to-4000.json", output)
        code, _ = self.invoke(["--run-dir","runs/formal/test","--resume-from",str(cp),"--steps","200"])
        self.assertEqual(code, 2)

    def test_external_and_symlink_run_destinations_rejected(self):
        code, _ = self.invoke(["--run-dir","/tmp/outside"])
        self.assertEqual(code, 2)
        link = self.root / "runs/formal/link"
        link.parent.mkdir(parents=True)
        link.symlink_to(self.root.parent)
        code, _ = self.invoke(["--run-dir",str(link / "escaped")])
        self.assertEqual(code, 2)

    def test_data_hash_and_unlisted_parquet_fail_closed(self):
        _, path, protocol, parquet = self.data_fixture()
        t.validate_data(self.root, protocol, path)
        parquet.write_text("changed")
        with self.assertRaisesRegex(t.TrainingError, "SHA256"):
            t.validate_data(self.root, protocol, path)

    def test_unlisted_parquet_and_unfrozen_dataset_rejected(self):
        _, path, protocol, _ = self.data_fixture()
        extra = self.write("artifacts/data/formal-v1/train/final-leak.parquet", "x")
        with self.assertRaisesRegex(t.TrainingError, "unlisted shard"):
            t.validate_data(self.root, protocol, path)
        extra.unlink()
        manifest = self.root / protocol["dataset_manifest"]["path"]
        data=json.loads(manifest.read_text());data["status"]="draft";manifest.write_text(json.dumps(data))
        receipt=json.loads(path.read_text());receipt["dataset_manifest"]=self.entry(manifest);path.write_text(json.dumps(receipt))
        protocol["dataset_manifest"]=self.entry(manifest)
        with self.assertRaisesRegex(t.TrainingError, "frozen"):
            t.validate_data(self.root, protocol, path)

    def test_checkpoint_marker_rng_and_state_shards_required(self):
        cp = self.checkpoint(40)
        t.complete_checkpoint(cp, 40)
        (cp / ".complete").write_text("")
        with self.assertRaisesRegex(t.TrainingError, "publication"):
            t.complete_checkpoint(cp, 40)
        (cp / ".complete").write_text("complete\n")
        (cp / "rng_state_rank3.pt").unlink()
        with self.assertRaises(RuntimeError):
            t.complete_checkpoint(cp, 40)

    def test_gpu_gate_refuses_single_card_and_wrong_uuid(self):
        devices=[{"uuid":"GPU-%d"%i} for i in range(4)]
        probe={"cuda_available":True,"gpus":[{"name":"H100"} for _ in range(4)],"attention_backend":"fa3",
               "attention_backward_passed":True,"attention_varlen_backward_passed":True,"native_kernel_forward_passed":True}
        pre={"mode":"executed","passed":True,"errors":[],"probe":probe}
        nccl={"schema_version":1,"check":"nccl_collectives","status":"passed","passed":True,"gpu_checked":True,
              "expected_gpus":4,"world_size":4,"backend":"nccl","collectives_passed":True,
              "observed_devices":devices,"ranks":[{"rank":i,"local_rank":i,"world_size":4,"device_uuid":"GPU-%d"%i,
              **{k:True for k in ("passed","all_reduce_passed","all_gather_passed","broadcast_passed","barrier_passed","process_group_destroyed")}} for i in range(4)]}
        t.validate_gpu_reports(pre,nccl,devices)
        nccl["ranks"][0]["device_uuid"]="GPU-other"
        with self.assertRaisesRegex(t.TrainingError,"UUID"):
            t.validate_gpu_reports(pre,nccl,devices)
        probe["gpus"]=probe["gpus"][:1]
        with self.assertRaisesRegex(t.TrainingError,"four-H100"):
            t.validate_gpu_reports(pre,nccl,devices)

    def test_receipt_cannot_substitute_a_different_same_count_prompt_file(self):
        receipt,path,protocol,_=self.data_fixture()
        other=self.write("data/other.txt","\\n".join("different%d"%i for i in range(10)))
        receipt["prompts"]=self.entry(other,count=10);path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(t.TrainingError,"frozen training"):
            t.validate_data(self.root,protocol,path)
        receipt["split"]="dev";path.write_text(json.dumps(receipt))
        with self.assertRaises(t.TrainingError):t.validate_data(self.root,protocol,path)

    def test_reader_audit_json_contents_not_only_outer_pass_flag(self):
        receipt,path,protocol,_=self.data_fixture()
        audit=self.root/receipt["validation"]["path"];data=json.loads(audit.read_text())
        data["trainer_reader"]["real_batches_read"]=0;audit.write_text(json.dumps(data))
        receipt["validation"]=self.entry(audit,status="passed",cpu_adapter=True);path.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(t.TrainingError,"Actual reader audit"):
            t.validate_data(self.root,protocol,path)

    def test_dev_json_cannot_change_frozen_caption(self):
        receipt,path,protocol,_=self.data_fixture()
        manifest=self.root/protocol["dataset_manifest"]["path"];data=json.loads(manifest.read_text())
        dev=self.root/data["splits"]["dev"]["validation_json"]["path"]
        dev.write_text(json.dumps({"data":[{"caption":"changed"}]}))
        data["splits"]["dev"]["validation_json"]=self.entry(dev);manifest.write_text(json.dumps(data))
        receipt["dataset_manifest"]=self.entry(manifest);path.write_text(json.dumps(receipt))
        protocol["dataset_manifest"]=self.entry(manifest)
        with self.assertRaisesRegex(t.TrainingError,"Dev JSON captions"):
            t.validate_data(self.root,protocol,path)

    def test_resume_budget_is_cumulative_and_unfinished_cost_fails_closed(self):
        run=self.root/"runs/formal/test"
        self.write("runs/formal/test/attempts/a/receipt.json",{"status":"failed","wall_seconds":60})
        self.write("runs/formal/test/attempts/b/receipt.json",{"status":"succeeded","wall_seconds":30})
        self.assertEqual(t.remaining_budget(run,100),(10,90))
        with self.assertRaisesRegex(t.TrainingError,"exhausted"):t.remaining_budget(run,90)
        self.write("runs/formal/test/attempts/c/receipt.json",{"status":"running"})
        with self.assertRaisesRegex(t.TrainingError,"unfinished"):t.remaining_budget(run,200)

    def test_budget_requires_measured_basis_and_rejects_nonfinite_limits(self):
        overlay=self.root/"configs/train/formal_dmd2.json"
        receipt=self.write("receipt.json",{"synthetic":True})
        basis=self.write("basis.json",{"synthetic":True})
        protocol={"schema_version":1,"scope":"formal-training","protocol_version":"fixture","status":"ready",
                  "asset_variant":"native-conversion-v1","overlay":self.entry(overlay),"data_receipt":self.entry(receipt),
                  "training":{"max_outer_iterations":4000,"generator_update_interval":5},
                  "budget":{"status":"estimated_from_smoke","max_wall_hours":36,"max_gpu_hours":144,"basis":self.entry(basis)}}
        self.assertEqual(t.validate_protocol(self.root,protocol,overlay,receipt,4000),36*3600)
        with self.assertRaises(t.TrainingError):t.validate_protocol(self.root,protocol,overlay,receipt,4001)
        protocol["budget"]["max_wall_hours"]=float("nan")
        with self.assertRaises(t.TrainingError):t.validate_protocol(self.root,protocol,overlay,receipt,100)

    def test_silent_child_timeout_is_enforced_without_gpu(self):
        log=self.root/"timeout.log"
        with self.assertRaises(TimeoutError):
            t.run_logged([sys.executable,"-c","import time; time.sleep(5)"],
                         self.root,dict(os.environ),log,0.05)
        self.assertTrue(log.is_file())

    def test_merge_initializes_every_role_from_original_local_base(self):
        recipe=self.write("upstream.json",copy.deepcopy(self.config));overlay=self.root/"configs/train/formal_dmd2.json"
        output=self.root/"runtime.json"
        context={"model":"/local/original-base","data":"/formal/train","run":"/formal/run","steps":123,
                 "resume":None,"validation":"/formal/dev.json","run_name":"run"}
        stub=types.ModuleType("yaml");stub.safe_load=json.loads
        with mock.patch.dict(sys.modules,{"yaml":stub}), mock.patch.object(sys,"argv",
             ["merge",str(recipe),str(overlay),json.dumps(context),str(output)]),contextlib.redirect_stdout(io.StringIO()):
            exec(compile(t.MERGE,"merge","exec"),{})
        merged=json.loads(output.read_text())
        self.assertEqual({v["init_from"] for v in merged["models"].values()},{"/local/original-base"})
        self.assertFalse(merged["models"]["teacher"]["trainable"])
        self.assertEqual(merged["training"]["loop"]["max_train_steps"],123)
        self.assertEqual(merged["callbacks"]["validation"]["guidance_scale"],1.0)

    def test_pinned_final_save_handles_nonmultiple_target(self):
        path=ROOT/"third_party/FastVideo/fastvideo/train/utils/checkpoint.py"
        if not path.exists():self.skipTest("locked checkout required")
        tree=ast.parse(path.read_text());found=None
        for node in ast.walk(tree):
            if isinstance(node,ast.FunctionDef) and node.name=="save_final":
                found=node;break
        self.assertIsNotNone(found)
        namespace={}
        exec(compile(ast.Module(body=[found],type_ignores=[]),"pinned-save-final","exec"),namespace)
        saved=[]
        manager=types.SimpleNamespace(config=types.SimpleNamespace(save_steps=200),_last_saved_step=0,save=saved.append)
        namespace["save_final"](manager,123)
        self.assertEqual(saved,[123])
        manager._last_saved_step=123
        namespace["save_final"](manager,123)
        self.assertEqual(saved,[123])
        changed=copy.deepcopy(self.config)
        changed["training"]["checkpoint"]["training_state_checkpointing_steps"]=0
        with self.assertRaisesRegex(t.TrainingError,"Positive checkpoint"):
            t.validate_overlay(changed)

    def test_overlay_training_fields_exist_in_actual_locked_schema(self):
        source=ROOT/"third_party/FastVideo/fastvideo/train/utils/training_config.py"
        if not source.exists():self.skipTest("locked checkout required for source-schema audit")
        nodes=ast.parse(source.read_text())
        fields={n.name:{s.target.id for s in n.body if isinstance(s,ast.AnnAssign) and isinstance(s.target,ast.Name)}
                for n in nodes.body if isinstance(n,ast.ClassDef)}
        self.assertFalse(set(self.config["training"])-fields["TrainingConfig"])
        mapping={"distributed":"DistributedConfig","data":"DataConfig","optimizer":"OptimizerConfig",
                 "loop":"TrainingLoopConfig","checkpoint":"CheckpointConfig","tracker":"TrackerConfig","model":"ModelTrainingConfig"}
        for section,name in mapping.items():
            self.assertFalse(set(self.config["training"][section])-fields[name],section)
        t.validate_overlay(self.config)
        broken=copy.deepcopy(self.config);broken["training"]["distributed"]["num_gpus"]=1
        with self.assertRaises(t.TrainingError):t.validate_overlay(broken)


if __name__ == "__main__":
    unittest.main()
