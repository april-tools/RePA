import logging

from lightning import Trainer

from src.dataset.dataset import UCIDataModule
from src.logger import LocalLogger
from src.measure.c2st import c2st_linear, c2st_xgboost
from src.measure.perf_callback import PerformanceCallback
from src.train_module import TrainGenModel


def eval_perf(module: TrainGenModel, datamodule: UCIDataModule, logger: LocalLogger):
    datamodule.batch_size = 64
    trainer = Trainer(
        enable_checkpointing=False,
        accelerator=module.train_config.accelerator,
        devices=module.train_config.device,
        logger=False,
        default_root_dir=logger.log_dir,
        num_sanity_val_steps=0,
        callbacks=[PerformanceCallback(logger)],
        inference_mode=True,
        check_val_every_n_epoch=1,
        log_every_n_steps=0,
        max_steps=200,
        limit_train_batches=200,
        limit_val_batches=200,
        limit_test_batches=200,
    )

    logger.summary["performance_status"] = "RUNNING"
    logger.flush_summary()
    try:
        trainer.fit(module, datamodule=datamodule)
        trainer.test(module, datamodule=datamodule)

        logger.summary["performance_status"] = "SUCCESS"
        logger.flush_summary()
    except Exception as e:
        import traceback

        tb = traceback.format_exc()
        logger.summary["performance_exception"] = str(e)
        logger.summary["performance_trace"] = tb
        logger.summary["performance_status"] = "FAILED"
        logger.flush_summary()
        logging.exception(f"Error Caught: {e}")


def eval_samples(module: TrainGenModel, datamodule: UCIDataModule, logger: LocalLogger):
    try:
        logger.summary["sample_status"] = "RUNNING"
        orig_df = datamodule.load_df("train")
        module = module.cuda()
        samples = module.model.sample(len(orig_df))
        sample_df = datamodule.transform.reverse_transform(samples)
        xgboost_res = c2st_xgboost(orig_df, sample_df)
        linear_res = c2st_linear(orig_df, sample_df)
        logging.info(f"c2st_xgboost : {xgboost_res}")
        logging.info(f"c2st_linear : {linear_res}")

        logger.log_dict(xgboost_res, name="sample_metrics")
        logger.log_dict(linear_res, name="sample_metrics")
        logger.summary["sample_status"] = "SUCCESS"
    except Exception as e:
        import traceback

        tb = traceback.format_exc()
        logger.summary["sample_exception"] = str(e)
        logger.summary["sample_trace"] = tb
        logger.summary["sample_status"] = "FAILED"
        logger.flush_summary()
        logging.exception(f"Error Caught: {e}")
