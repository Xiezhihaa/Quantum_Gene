from quantum_gene.optimizer import model

def create_trainer(cfg, results):
    return model(
        results=results,
        drop_zero=cfg.model.drop_zero,
        epochs=cfg.trainer.epochs,
        learning_rate=cfg.trainer.optimizer.lr,
        scheduler_step_size=cfg.trainer.scheduler.step_size,
        scheduler_gamma=cfg.trainer.scheduler.gamma,
        method=cfg.trainer.method,
        optimizer_type=cfg.trainer.optimizer.cls,
        train_encoder=cfg.trainer.train_encoder,
        loss_threshold=cfg.trainer.loss_threshold,
        time_out=cfg.trainer.time_out,
        symmetry=cfg.model.symmetry,
        device=cfg.device,
        backend=cfg.model.backend,
        output_dir=cfg.output
    )
