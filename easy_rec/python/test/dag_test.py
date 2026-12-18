import unittest

from easy_rec.python.utils.dag import DAG


class DagTest(unittest.TestCase):

  def test_rename_preserves_incoming_and_outgoing_edges(self):
    dag = DAG()
    dag.from_dict({'input': ['embed'], 'embed': ['score'], 'score': []})
    dag.rename_edges('embed', 'features')
    self.assertEqual(dag.predecessors('features'), ['input'])
    self.assertEqual(dag.downstream('features'), ['score'])
    self.assertEqual(dag.topological_sort(), ['input', 'features', 'score'])

  def test_rename_rejects_existing_destination_without_changing_graph(self):
    dag = DAG()
    dag.from_dict({'input': ['score'], 'score': []})
    with self.assertRaises(KeyError):
      dag.rename_edges('input', 'score')
    self.assertEqual(dag.topological_sort(), ['input', 'score'])


if __name__ == '__main__':
  unittest.main()
