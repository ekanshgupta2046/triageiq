from triageiq.paths import PROJECT_ROOT, CONFIG_DIR

def test_project_root_is_the_repo_root():
    assert (PROJECT_ROOT / "src" / "triageiq").is_dir()

def test_thresholds_file_is_found_through_paths():
    assert (CONFIG_DIR / "thresholds.yaml").exists()