from copy import deepcopy
import json
import unittest
import numpy as np

from tools.wbt_parity import compare_inputs


def summary():
    return {'lang':'Put the goods on the shelves.','arm_type':'dual_with_legs','robot_type':'unitree',
            'image_roles':['head_left','cam_wrist_left','cam_wrist_right'],
            'state':[0.]*60,'state_mask':[True]*60,'action_mask':[True]*54,
            'images':[{'shape':[336,448,3],'sha256':letter*64} for letter in 'abc']}


class InputComparisonTests(unittest.TestCase):
    def test_identical_summaries_pass_without_mutation(self):
        reference=summary();actual=deepcopy(reference)
        before=deepcopy((reference,actual))
        self.assertEqual(compare_inputs(reference,actual),{
            'passed':True,'different_fields':[],'state_max_abs_error':0.})
        self.assertEqual((reference,actual),before)

    def test_metadata_and_masks_name_the_changed_field(self):
        changes={'lang':'another task','arm_type':'single_left','robot_type':'other',
                 'image_roles':['cam_wrist_left','head_left','cam_wrist_right'],
                 'state_mask':[False]+[True]*59,'action_mask':[True]*53}
        for field,value in changes.items():
            with self.subTest(field=field):
                reference=summary();actual=deepcopy(reference);actual[field]=value
                result=compare_inputs(reference,actual)
                self.assertFalse(result['passed'])
                self.assertEqual(result['different_fields'],[field])

    def test_state_error_is_measured_but_not_used_as_a_tolerance(self):
        for difference in [.25,1e-12]:
            with self.subTest(difference=difference):
                reference=summary();actual=deepcopy(reference);actual['state'][7]=difference
                result=compare_inputs(reference,actual)
                self.assertFalse(result['passed'])
                self.assertEqual(result['different_fields'],['state'])
                self.assertEqual(result['state_max_abs_error'],difference)

    def test_invalid_state_shapes_and_types_have_no_numeric_error(self):
        bad_states=[[],[0.]*59,[[0.] for _ in range(60)],[[0.],[0.,1.]],
                    ['not numeric']*60,[None]*60,[True]*60,[1j]*60,None]
        for value in bad_states:
            with self.subTest(value=value):
                reference=summary();actual=deepcopy(reference);actual['state']=value
                result=compare_inputs(reference,actual)
                self.assertFalse(result['passed'])
                self.assertEqual(result['different_fields'],['state'])
                self.assertIsNone(result['state_max_abs_error'])

    def test_matching_invalid_states_still_fail(self):
        for value in [[],[[0.]]*60,[float('nan')]*60,[float('inf')]*60]:
            reference=summary();reference['state']=value
            result=compare_inputs(reference,deepcopy(reference))
            self.assertFalse(result['passed'])
            self.assertIn('state',result['different_fields'])
            self.assertIsNone(result['state_max_abs_error'])
            json.dumps(result,allow_nan=False)

    def test_nonfinite_state_on_either_side_fails(self):
        for side in ['reference','actual']:
            for value in [float('nan'),float('inf'),float('-inf')]:
                reference=summary();actual=deepcopy(reference)
                target=reference if side=='reference' else actual
                target['state'][3]=value
                result=compare_inputs(reference,actual)
                self.assertFalse(result['passed'])
                self.assertIsNone(result['state_max_abs_error'])
                json.dumps(result,allow_nan=False)

    def test_image_shape_hash_and_order_have_specific_paths(self):
        for field,value in [('shape',[320,448,3]),('sha256','d'*64)]:
            reference=summary();actual=deepcopy(reference);actual['images'][1][field]=value
            result=compare_inputs(reference,actual)
            self.assertEqual(result['different_fields'],[f'images[1].{field}'])
        reference=summary();actual=deepcopy(reference)
        actual['images'][0],actual['images'][1]=actual['images'][1],actual['images'][0]
        self.assertEqual(compare_inputs(reference,actual)['different_fields'],
                         ['images[0].sha256','images[1].sha256'])

    def test_missing_and_extra_cameras_cannot_be_hidden_by_zip(self):
        for count in [0,2,4]:
            reference=summary();actual=deepcopy(reference)
            actual['images']=(actual['images']*2)[:count]
            result=compare_inputs(reference,actual)
            self.assertFalse(result['passed'])
            self.assertIn('images.length',result['different_fields'])

    def test_missing_required_fields_are_reported_even_if_missing_on_both_sides(self):
        for field in summary():
            for both in [False,True]:
                reference=summary();actual=deepcopy(reference);actual.pop(field)
                if both:reference.pop(field)
                result=compare_inputs(reference,actual)
                self.assertFalse(result['passed'])
                self.assertIn(field,result['different_fields'])

    def test_invalid_images_do_not_crash_the_comparison(self):
        for value,path in [(None,'images'),({},'images'),([None]*3,'images[0]'),
                           ([{}]*3,'images[0].shape')]:
            reference=summary();actual=deepcopy(reference);actual['images']=value
            result=compare_inputs(reference,actual)
            self.assertFalse(result['passed'])
            self.assertIn(path,result['different_fields'])

    def test_extra_summary_fields_preserve_whole_dictionary_comparison(self):
        reference=summary();actual=deepcopy(reference);actual['new_field']='unexpected'
        self.assertEqual(compare_inputs(reference,actual)['different_fields'],['new_field'])
        reference['new_field']='unexpected'
        self.assertTrue(compare_inputs(reference,actual)['passed'])
        actual['images'][1]['dtype']='uint8'
        self.assertEqual(compare_inputs(reference,actual)['different_fields'],['images[1].dtype'])

    def test_numpy_vectors_are_supported(self):
        reference=summary();actual=deepcopy(reference)
        for field in ['state','state_mask','action_mask']:
            actual[field]=np.asarray(actual[field])
        self.assertTrue(compare_inputs(reference,actual)['passed'])


if __name__=='__main__':
    unittest.main()
