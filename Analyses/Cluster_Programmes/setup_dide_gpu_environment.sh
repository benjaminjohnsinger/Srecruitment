module reset
module unuse /modules/modules/all
module use /modules/modules/all/Core
module load GCCcore/14.3.0 OpenSSL/3 Python/3.13.5

export PIP_CACHE_DIR=/tmp/$USER/pip-cache
python -m venv ~/Srecruitment/jax_env
source ~/Srecruitment/jax_env/bin/activate

pip install --upgrade pip
pip install "jax[cuda12]" h5py ipython matplotlib numpy pandas scikit-learn scipy tqdm \
  optax==0.2.6 diffrax==0.7.0 equinox==0.13.2 flax==0.12.4 numpyro==0.19.0 \
  evosax==0.2.0 optimistix==0.0.10 lineax==0.0.8 orbax-checkpoint==0.11.33 \
  chex==0.1.91 jaxtyping==0.3.2 corner==2.2.2 seaborn==0.13.2 statsmodels==0.14.4 \
  pyreadstat==1.2.8 openpyxl==3.1.5 pdfplumber==0.11.9