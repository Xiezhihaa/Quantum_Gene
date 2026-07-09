import hydra
from omegaconf import DictConfig
from quantum_gene.train_pipeline import TrainPipeline


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg: DictConfig):
    pipeline = TrainPipeline(cfg)
    pipeline.run()


if __name__ == "__main__":
    main()