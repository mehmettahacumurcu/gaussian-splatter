import ast
import base64
import hashlib
import io
import zipfile

import nbformat
import pytest
from pydantic import ValidationError

from backend.notebooks.pipeline_library import PipelineNotebookSpec, build_pipeline_notebook
from backend.notebooks.source import NotebookSource, REPOSITORY_URL

SOURCE = NotebookSource(REPOSITORY_URL, 'a' * 40, '4dgs-studio.static-notebook', 1)


@pytest.mark.parametrize('pipeline,mode', [('native', 'folder'), ('hybrid', 'dataset_zip'), ('spirula', 'video'), ('spirula', 'dataset_folder')])
def test_all_pipelines_generate_clean_parseable_notebooks(pipeline, mode):
    spec = PipelineNotebookSpec(pipeline=pipeline, input_mode=mode, input_path='captures/room')
    notebook = build_pipeline_notebook(spec, source=SOURCE)
    nbformat.validate(notebook)
    assert notebook.metadata['pipeline']['id'] == pipeline
    for cell in notebook.cells:
        if cell.cell_type == 'code':
            ast.parse(cell.source)
            assert cell.outputs == [] and cell.execution_count is None


def test_hybrid_parameters_and_bundle_are_portable():
    path = "captures/room'; raise RuntimeError('injection'); #.zip"
    nb = build_pipeline_notebook(PipelineNotebookSpec(pipeline='hybrid', input_mode='dataset_zip', input_path=path, iterations=61000, max_gaussians=4000000), source=SOURCE)
    sources = '\n'.join(c.source for c in nb.cells if c.cell_type == 'code')
    assignments = {n.targets[0].id: n.value for n in ast.walk(ast.parse(sources)) if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    assert ast.literal_eval(assignments['DATASET_PATH']) == '/content/drive/MyDrive/' + path
    assert ast.literal_eval(assignments['ITERATIONS_OVERRIDE']) == 61000
    raw = base64.b64decode(ast.literal_eval(assignments['BUNDLE_B64']))
    assert hashlib.sha256(raw).hexdigest() == ast.literal_eval(assignments['BUNDLE_SHA256'])
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        assert 'spirula_import.py' in archive.namelist()
        assert 'backend/model/trainer.py' in archive.namelist()
    assert 'E:\\' not in sources and 'C:/Users/TAHA' not in sources


def test_spirula_configuration_and_recovery():
    nb = build_pipeline_notebook(PipelineNotebookSpec(pipeline='spirula', input_mode='video', input_path='captures/test.MOV', preset='quality', fps=8), source=SOURCE)
    src = '\n'.join(c.source for c in nb.cells if c.cell_type == 'code')
    tree = ast.parse(src)
    vals = {n.targets[0].id: n.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    assert ast.literal_eval(vals['TRAIN_ITERATIONS']) == 50000
    assert ast.literal_eval(vals['TRAIN_CAP_MAX']) == 3000000
    assert ast.literal_eval(vals['SFM_QUALITY']) == 'extreme'
    assert ast.literal_eval(vals['TRAIN_APPEARANCE']) is True
    assert ast.literal_eval(vals['FLOATER_SUPPRESSION']) == 'off'
    assert ast.literal_eval(vals['TARGET_FPS']) == 8
    assert 'accepted_exit_codes=(0, 3)' in src
    assert 'validate_geometry_maps' in src
    assert "'--quality', TRAIN_QUALITY" in src


def test_spirula_notebook_matches_local_settings():
    """'Notebook üret' and 'local başlat' resolve the same run from the same settings."""
    from backend.spirula_run.settings import SpirulaSettings, resolve
    knobs = dict(preset='baseline', iterations=42000, cap_max=2_000_000, sfm_quality='extreme',
                 appearance=False, floater_suppression='mild', resolution_divisor=2)
    nb = build_pipeline_notebook(PipelineNotebookSpec(pipeline='spirula', input_mode='video', input_path='c/t.MOV',
        **{('max_gaussians' if k == 'cap_max' else k): v for k, v in knobs.items()}), source=SOURCE)
    src = '\n'.join(c.source for c in nb.cells if c.cell_type == 'code')
    vals = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(src).body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and isinstance(n.value, ast.Constant)}
    run = resolve(SpirulaSettings(**knobs))
    assert (vals['TRAIN_QUALITY'], vals['TRAIN_ITERATIONS'], vals['TRAIN_CAP_MAX'], vals['SFM_QUALITY']) == \
        (run.quality, run.iterations, run.cap_max, run.sfm_quality)
    assert (vals['TRAIN_APPEARANCE'], vals['FLOATER_SUPPRESSION'], vals['TRAIN_RESOLUTION_DIVISOR']) == \
        (run.appearance, run.floater_suppression, run.resolution_divisor)
    assert "'--use-bilateral-grid', 'false', '--use-ppisp', 'false'" in src
    assert "'--floater-suppression', FLOATER_SUPPRESSION" in src


def test_spirula_generated_gate_and_geometry_cells(tmp_path, monkeypatch):
    """Execute generated cells with a fake external CLI, including Windows without symlinks."""
    import shutil
    from pathlib import Path
    from PIL import Image
    from tests.spirula_run.fake_spirula import write_images_bin

    nb = build_pipeline_notebook(PipelineNotebookSpec(
        pipeline='spirula', input_mode='dataset_folder', input_path='data/AB',
        street_gate=True, street_min_sources=2, allow_partial=True), source=SOURCE)
    cells = {cell.id: cell.source for cell in nb.cells if cell.cell_type == 'code'}
    dataset = tmp_path / 'dataset'
    names = {f'{clip}/{i:03d}.jpg' for clip in ('A', 'B') for i in range(10)}
    for name in names:
        image = dataset / 'images' / name
        mask = dataset / 'masks' / Path(name).with_suffix('.png')
        image.parent.mkdir(parents=True, exist_ok=True)
        mask.parent.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (32, 24)).save(image)
        Image.new('L', (32, 24), 255).save(mask)
    write_images_bin(dataset / 'sparse/0/images.bin', sorted(names)[:2])
    write_images_bin(dataset / 'sparse/1/images.bin', sorted(names))

    def require(condition, message, stage):
        if not condition:
            raise RuntimeError(message)

    def geometry(label, args, **kwargs):
        root = Path(args[2])
        for name in names:
            for kind, mode in [('normals', 'RGB'), ('depths', 'I;16')]:
                path = root / kind / Path(name).with_suffix('.png')
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new(mode, (32, 24), 120).save(path)
        assert kwargs['accepted_exit_codes'] == (0, -11)
        return 'done: 20 written, 0 already there\nEXIT_CODE: -11'

    ns = dict(WORK=tmp_path, OUT=tmp_path / 'outputs', DATASET=dataset, IMAGE_DIR=dataset / 'images', manifest={},
              require=require, run_logged=geometry, save_manifest=lambda: None, BINARY='spirula',
              GPU_SELECTOR='auto', sync_dataset_snapshot=lambda: None, image_name_set=names)
    exec(cells['ultra-02'], ns)
    exec(cells['spirula-checks'], ns)
    assert ns['STREET_GATE'] and ns['STREET_MIN_SOURCES'] == 2
    best, sfm = ns['select_training_model'](dataset, names)
    ns.update(RECON_DIR=best, coverage=sfm['coverage'], dominant_share=sfm['dominant_component_share'],
              required_sources=2)
    ns['manifest']['inputs'] = ns['validate_training_inputs'](dataset, names)
    with pytest.raises(RuntimeError, match='Sokak'):
        exec(cells['ultra-14'], ns)
    assert ns['TRAIN_DATASET'] is None
    ns['check_street'] = lambda *a, **kw: {'passed': True, 'model_path': str(best), 'failures': []}
    monkeypatch.setattr(Path, 'symlink_to', lambda path, target, **kw: shutil.copytree(target, path))
    exec(cells['ultra-14'], ns)
    assert (ns['TRAIN_DATASET'] / 'masks/B/009.png').exists()
    assert ns['registered_names'](ns['TRAIN_DATASET'] / 'sparse/0/images.bin') == sorted(names)
    exec(cells['ultra-16'], ns)
    assert ns['manifest']['geometry']['depth_map_count'] == 20
    exec(cells['ultra-18'].split('def mirror_completed_checkpoint', 1)[0], ns)
    assert ns['args'][ns['args'].index('--apply-loss-for-mask') + 1] == '0'
    assert ns['args'][ns['args'].index('--mask-dir') + 1] == 'masks'


@pytest.mark.parametrize('kwargs', [
    dict(pipeline='hybrid', input_mode='video', input_path='x'),
    dict(pipeline='native', input_mode='dataset_zip', input_path='x'),
    dict(pipeline='spirula', input_mode='video', input_path='../bad'),
    dict(pipeline='spirula', input_mode='video', input_path='D:/video.mov'),
    dict(pipeline='spirula', input_mode='video', input_path='x', fps=0),
])
def test_invalid_requests_fail_before_generation(kwargs):
    with pytest.raises(ValidationError):
        PipelineNotebookSpec(**kwargs)
