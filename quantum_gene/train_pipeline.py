from omegaconf import OmegaConf
from quantum_gene.factory import create_trainer
from quantum_gene.data_pipeline import create_training_results

class TrainPipeline:
    def __init__(self, cfg):
        self.cfg = cfg

    def run(self):
        results = create_training_results(self.cfg)

        print("\n--- Dataset Summary ---")
        print(f"Dataset: {self.cfg.data.name}")
        print(f"Number of samples/cells: {results['n_samples']}")
        print(f"Number of genes: {results['ngenes']}")
        print(f"Genes: {', '.join(results['genes'])}")

        trainer = create_trainer(self.cfg, results)

        theta, matrix = trainer.train()

        config_path = f"{self.cfg.output}/config.yaml"
        OmegaConf.save(self.cfg, config_path)

        return theta, matrix