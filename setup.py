from setuptools import setup, find_packages

exec(open('denoising_diffusion_pytorch/version.py').read())

setup(
    name='voxel-diffusion-cut',
    packages=find_packages(include=['app', 'app.*', 'denoising_diffusion_pytorch', 'denoising_diffusion_pytorch.*']),
    version=__version__,
    license='MIT',
    description='VoxelDiffusionCut: internal-structure estimation with conditional diffusion and cutting-action planning',
    python_requires='>=3.10',
    install_requires=[
        # torch / torchvision: install the CUDA build that matches your driver first (see README)
        'torch>=2.1',
        'torchvision>=0.16',
        'numpy<2',
        'hydra-core>=1.3',
        'omegaconf>=2.3',
        'einops==0.7.0',
        'ema-pytorch==0.4.2',
        'accelerate==0.27.2',
        'tensorboard',
        'tqdm',
        'pyvista==0.43.3',
        'vtk==9.3.1',
        'opencv-python-headless',
        'pillow',
        'pyyaml',
        'scikit-image',
        'matplotlib',
        'natsort',
        'packaging',
    ],
    extras_require={
        # optional: saves `git diff` of the working tree into each run directory
        'git': ['gitpython'],
    },
)
