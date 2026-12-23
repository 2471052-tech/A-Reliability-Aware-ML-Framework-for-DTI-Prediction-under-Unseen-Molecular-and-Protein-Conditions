
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from Bio.SeqUtils.ProtParam import ProteinAnalysis
_DATA.clear()

drugs = pd.read_csv(DIRS['data'] / 'drugs.csv')
prots = pd.read_csv(DIRS['data'] / 'proteins.csv')
assert (drugs['drug_idx'].values == np.arange(len(drugs))).all()
assert (prots['prot_idx'].values == np.arange(len(prots))).all()


morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=CFG['fp_radius'], fpSize=CFG['fp_bits'])
def morgan_bits(smiles):
    mol = Chem.MolFromSmiles(smiles)
    fp = morgan_gen.GetFingerprint(mol)
    arr = np.zeros((CFG['fp_bits'],), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return arr

drug_fp = np.stack([morgan_bits(s) for s in drugs['canon_smiles']]).astype(np.uint8)
print('Drug fingerprint matrix:', drug_fp.shape)
print('Average bits set per drug:', round(float(drug_fp.sum(1).mean()), 1),
      '| bit positions never set:', int((drug_fp.sum(0) == 0).sum()))
assert (drug_fp[:3] == np.stack([morgan_bits(s) for s in drugs['canon_smiles'][:3]])).all()
print('Reproducibility check passed (fingerprints recomputed identically).')

AA = STD_AA
PAIRS = {a + b: i for i, (a, b) in enumerate(itertools.product(AA, AA))}
PHYS_NAMES = ['PHYS_log10_length', 'PHYS_mol_weight', 'PHYS_aromaticity', 'PHYS_instability',
              'PHYS_isoelectric_pt', 'PHYS_gravy', 'PHYS_frac_helix', 'PHYS_frac_turn',
              'PHYS_frac_sheet', 'PHYS_charge_pH7_4']

def protein_features(seq):
    clean = ''.join(a for a in seq if a in AA)       # non-standard residues are ignored
    n = len(clean)
    aac = np.array([clean.count(a) / n for a in AA], dtype=np.float32)
    blocks = [aac]
    if CFG['use_dpc']:
        dpc = np.zeros(400, dtype=np.float32)
        for i in range(n - 1):
            dpc[PAIRS[clean[i:i + 2]]] += 1
        blocks.append(dpc / max(n - 1, 1))
    pa = ProteinAnalysis(clean)
    helix, turn, sheet = pa.secondary_structure_fraction()
    phys = np.array([math.log10(n), pa.molecular_weight(), pa.aromaticity(), pa.instability_index(),
                     pa.isoelectric_point(), pa.gravy(), helix, turn, sheet, pa.charge_at_pH(7.4)],
                    dtype=np.float32)
    blocks.append(phys)
    return np.concatenate(blocks)

prot_feat = np.stack([protein_features(s) for s in prots['sequence']]).astype(np.float32)
print('Protein feature matrix:', prot_feat.shape)
assert not np.isnan(prot_feat).any(), 'NaN in protein features'
assert np.allclose(prot_feat[0], protein_features(prots['sequence'][0]))
print('Reproducibility check passed.')


names_prot = ['AAC_' + a for a in AA]
blocks_info = {'AAC': [0, 20]}
if CFG['use_dpc']:
    names_prot += ['DPC_' + p for p in PAIRS]
    blocks_info['DPC'] = [20, 420]
blocks_info['PHYS'] = [len(names_prot), len(names_prot) + len(PHYS_NAMES)]
names_prot += PHYS_NAMES
assert len(names_prot) == prot_feat.shape[1]
names_drug = ['FP_%d' % i for i in range(CFG['fp_bits'])]

np.save(DIRS['features'] / 'drug_fp.npy', drug_fp)
np.save(DIRS['features'] / 'prot_feat.npy', prot_feat)
with open(DIRS['features'] / 'feature_names.json', 'w') as f:
    json.dump({'drug': names_drug, 'protein': names_prot, 'protein_blocks': blocks_info,
               'fp_radius': CFG['fp_radius'], 'fp_bits': CFG['fp_bits']}, f)
print('Saved features. Pair feature length =', drug_fp.shape[1] + prot_feat.shape[1])
