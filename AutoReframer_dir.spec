# -*- mode: python ; coding: utf-8 -*-
import os

block_cipher = None

project_root = os.getcwd()
insight_path = os.path.join(project_root, 'venv', 'Lib', 'site-packages', 'insightface')

a = Analysis(
    ['app\\main.py'],
    pathex=[],
    binaries=[],
    datas=[
        ('TalkNet_ASD', 'TalkNet_ASD'),
        ('assets', 'assets'),
        ('models', 'models'),
        (insight_path, 'insightface'),
        ('TalkNet_ASD/checkpoint', 'TalkNet_ASD/checkpoint'),
        ('ffmpeg', 'ffmpeg'),
    ],
    hiddenimports=[
        'cv2',
        'numpy',
        'scipy',
        'scenedetect',
        'insightface',
        'insightface.model_zoo.landmark',
        'insightface.utils.transform',
        'insightface.model_zoo.model_zoo',
        'onnxruntime',
        'python_speech_features',
        'torch',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

splash = Splash(
    'assets/splash.png',
    binaries=a.binaries,
    datas=a.datas,
    text_pos=(140, 380),
    text_size=10,
    text_color='#3D5FB3',
)

exe = EXE(
    pyz,
    a.scripts,
    splash,
    [],
    name='AutoReframer',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=['assets\\icon.ico'],
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    splash.binaries,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='AutoReframer',
)