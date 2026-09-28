import os, time, sys, yaml, numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
sys.path.insert(0, os.path.abspath("external/msrlstm"))
from models import MSRLSTMNP
cfg = yaml.safe_load(open("configs/models/msrlstm_small.yaml"))
N = 8192
x = np.load("datasets/processed/prebuilt/p2_fs1_accgyr/x.npy", mmap_mode="r")[:N]
y = np.load("datasets/processed/prebuilt/p2_fs1_accgyr/y.npy")
yy = np.eye(8)[y[:N]]
nf = x.shape[1]
names = ["laccx","laccy","laccz","gyrx","gyry","gyrz","magx","magy","magz"]
d = {f"{n}_input": x[:, :, i].reshape(N,nf,1).astype(np.float32) for i,n in enumerate(names)}
mode = os.environ.get("BENCH_MODE", "cpu")
if mode == "gpu":
    pass
else:
    tf.config.set_visible_devices([], "GPU")
def make():
    model = MSRLSTMNP(nf, cfg["model_args"], cfg.get("datatype","SHL")).build_model()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05), metrics=["accuracy"])
    return model
m = make(); t=time.time(); m.fit(d, yy, batch_size=512, epochs=3, verbose=0); dt=time.time()-t
print(f"{mode}: {dt:.1f}s for 3 epochs of 16 batches => {dt/48*1000:.0f} ms/step")
