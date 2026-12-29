import unittest

import torch
from rdkit import Chem
from units.data import ATOM_DICT,UNSPECIFIED_BOND_IDX,mol2graphinfo
from units.encoder.graph_encoder import GraphEncoder


class TestGraphFeatures(unittest.TestCase):
    def test_endpoint_bonds(self):
        for smiles, bond_type, stereo in [(r'F/C=C\F',1,6), ('F/C=C/F',1,7), ('[Mo]$[Mo]',6,0)]:
            with self.subTest(smiles=smiles):
                mol = Chem.MolFromSmiles(smiles,sanitize=False)
                mol.UpdatePropertyCache(strict=False)
                Chem.GetSymmSSSR(mol)
                Chem.SetBondStereoFromDirections(mol)
                _,_,edge_attr,_ = mol2graphinfo(mol,0,1)
                self.assertEqual(edge_attr[edge_attr[:,0] == bond_type,2].tolist(),[stereo,stereo])

    def test_atom_types(self):
        symbols = ['He','Be','Ar','Sc','Rb','Sr','Y','Xe','La','Po','At']
        mol = Chem.MolFromSmiles('.'.join(f'[{symbol}]' for symbol in symbols))
        x,_,_,_ = mol2graphinfo(mol,0,1)
        self.assertEqual(ATOM_DICT['unk'],64)
        self.assertEqual(x[:,0].tolist(),list(range(65,76)))

    def test_legacy_embeddings_and_self_loops(self):
        mol = Chem.MolFromSmiles('[Mo]$[Mo]',sanitize=False)
        mol.UpdatePropertyCache(strict=False)
        Chem.GetSymmSSSR(mol)
        x,edge_index,edge_attr,_ = mol2graphinfo(mol,0,1)
        self.assertEqual(UNSPECIFIED_BOND_IDX,5)
        for gnn_type in ['gcn','gin']:
            with self.subTest(gnn_type=gnn_type):
                encoder = GraphEncoder(gnum_layer=2,emb_dim=8,gnn_type=gnn_type)
                state = encoder.state_dict()
                for i, size in enumerate([65,11,7,6,3,2,7,5,3,5],1):
                    key = f'x_embedding{i}.weight'
                    state[key] = state[key][:size].clone()
                for layer in range(2):
                    for i in [1,3]:
                        key = f'gnns.{layer}.edge_embedding{i}.weight'
                        state[key] = state[key][:6].clone()
                encoder.load_state_dict(state,strict=True)
                torch.testing.assert_close(encoder.x_embedding1.weight[ATOM_DICT['Y']],
                                           state['x_embedding1.weight'][ATOM_DICT['unk']])
                bond_ids = []
                encoder.gnns[0].edge_embedding1.register_forward_pre_hook(
                    lambda module, inputs: bond_ids.extend(inputs[0].tolist()))
                encoder(x,edge_index,edge_attr)
                self.assertEqual(bond_ids,[6,6,5,5])


if __name__ == '__main__':
    unittest.main()
