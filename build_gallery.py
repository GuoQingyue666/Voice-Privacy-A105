"""Export eight enrollment prototypes for the explicitly identified public example."""
from evaluation import ROOT, prepare, np
labels, vectors, _ = prepare(ROOT/'manifest-test.csv')
np.savez(ROOT/'demo/gallery.npz', labels=np.array(labels), vectors=vectors.cpu().numpy())
print(labels)
