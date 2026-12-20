from run_experiment import CONFIG, run


if __name__ == "__main__":
    CONFIG.update(server=True, edge_id=None, continual=False)
    run()
