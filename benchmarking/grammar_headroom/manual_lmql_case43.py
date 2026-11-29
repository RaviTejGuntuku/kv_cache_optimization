"""Handwritten native LMQL instructions for the OSC-EM records (case43)."""
import json
import lmql
from .manual_lmql_primitives import JSON_PATTERNS, json_value

from .structured_generation_session import ManualConstraintDeadEnd
from pathlib import Path
P43 = dict(JSON_PATTERNS)
P43.update(json.loads((Path(__file__).resolve().parents[2] / 'experiments/specs/structured_generation_headroom/manual/lmql/benchmark-stress-43.patterns.json').read_text()))

@lmql.query
async def records43(KIND, PREFIX=None):
    """lmql
    sample(temperature=0.6, top_p=0.95, top_k=20, chunksize=16)
        if PREFIX is not None:
            "{PREFIX}"
        start = len(context.prompt)
        P = P43
        stack = [(KIND, None)]
        while stack:
            kind, data = stack.pop()
            if kind == 'literal':
                "{data}"
            elif kind == 'scalar':
                "[SCALAR]" where REGEX(SCALAR, P[data])
            elif kind == 'nullable':
                "[NULL]" where REGEX(NULL, P['NULLABLE'])
                if NULL != 'null':
                    stack.append(data)
            elif kind == 'array':
                "[["
                "[EMPTY]" where REGEX(EMPTY, P['ARRAY_FIRST'])
                if EMPTY != ']':
                    stack.extend([('array_tail', data), (data, None)])
            elif kind == 'array_tail':
                "[END]" where REGEX(END, P['ARRAY_NEXT'])
                if END == ',':
                    stack.extend([('array_tail', data), (data, None)])
            elif kind == 'tail':
                record, seen = data
                # A closed record may end whenever all mandatory members emitted.
                remaining = [json.dumps(key) for key in P['OPTIONAL_KEYS'][record] if json.dumps(key) not in seen]
                if remaining:
                    "[END]" where REGEX(END, P['OBJECT_NEXT'])
                else:
                    "}}"
                    END = '}'
                if END == ',':
                    stack.append(('key', (record, seen)))
            elif kind == 'key':
                record, seen = data
                key_pattern = P['STRING']
                "[KEY]" where REGEX(KEY, key_pattern) and not KEY in seen
                seen = seen + [KEY]
                key = json.loads(KEY)
                if key not in P['OPTIONAL_KEYS'][record]:
                    raise ManualConstraintDeadEnd('manual_lmql43', [record, key], 'Unknown completed key in a closed record')
                ":"
                stack.append(('tail', (record, seen)))
                if record == 'Acquisition':
                    if key in ('beamshift', 'beamtilt', 'imageshift'):
                        stack.append(('nullable', ('BoundingBox2D', None)))
                    elif key in ('calibrated_defocus', 'nominal_defocus', 'temperature'):
                        stack.append(('nullable', ('Range', None)))
                    elif key in ('beamtiltgroups', 'calibrated_magnification', 'frames_per_movie', 'grids_imaged', 'images_generated', 'nominal_magnification'):
                        stack.append(('nullable', ('scalar', 'INTEGER')))
                    elif key in ('cryogen', 'detector_mode', 'gainref_flip_rotate', 'holder', 'holder_cryogen', 'microscope_software'):
                        stack.append(('nullable', ('scalar', 'STRING')))
                    elif key in ('energy_filter', 'image_size', 'specialist_optics'):
                        target = 'EnergyFilter' if key == 'energy_filter' else 'ImageSize' if key == 'image_size' else 'SpecialistOptics'
                        stack.append(('nullable', (target, None)))
                    elif key == 'exposure_time':
                        stack.append(('nullable', ('QuantityValue', None)))
                elif record == 'Instrument':
                    stack.append(('nullable', ('QuantityValue', None)))
                elif record == 'Organizational':
                    stack.append(('nullable', ('array', 'Grant')))
                elif record == 'Sample':
                    stack.append(('nullable', ('Grid', None) if key == 'grid' else ('array', 'Ligand')))
                elif record == 'Author':
                    stack.append(('nullable', ('scalar', 'BOOLEAN' if key == 'work_status' else 'STRING')))
                elif record == 'Funder':
                    stack.append(('scalar', 'ORGANIZATION') if key == 'type_org' else ('nullable', ('scalar', 'STRING')))
                elif record == 'Grant':
                    stack.append(('nullable', ('QuantityValue', None) if key == 'budget' else ('scalar', 'STRING')))
                elif record in ('BoundingBox2D', 'Range', 'Series'):
                    stack.append(('nullable', ('QuantityValue', None)))
                elif record == 'Grid':
                    if key in ('pretreatment_pressure', 'pretreatment_time'):
                        stack.append(('nullable', ('QuantityValue', None)))
                    else:
                        stack.append(('nullable', ('scalar', 'BOOLEAN' if key == 'film_support' else 'NUMBER' if key == 'mesh' else 'STRING')))
                elif record == 'ImageSize':
                    stack.append(('nullable', ('scalar', 'INTEGER')))
                elif record in ('EnergyFilter', 'Ligand', 'Molecule'):
                    stack.append(('nullable', ('scalar', 'STRING')))
                elif record == 'OverallMolecule':
                    stack.append(('nullable', ('QuantityValue', None)))
                elif record == 'Specimen':
                    stack.append(('nullable', ('scalar', 'STRING') if key == 'buffer' else ('QuantityValue', None)))
                elif record == 'SpecialistOptics':
                    target = 'ChromaticAberrationCorrector' if key == 'chromatic_aberration_corrector' else 'Phaseplate' if key == 'phaseplate' else 'SphericalAberrationCorrector'
                    stack.append(('nullable', (target, None)))
            else:
                # Each instruction list below is written from the record's formal
                # requirements. No schema or schema descriptors are runtime inputs.
                "{{"
                if kind == 'Acquisition':
                    steps = [('detector','scalar','STRING'), ('dose_per_movie','QuantityValue',None), ('date_time','scalar','STRING'), ('binning_camera','scalar','NUMBER'), ('pixel_size','QuantityValue',None)]
                elif kind == 'Instrument':
                    steps = [('microscope','scalar','STRING'), ('illumination','scalar','STRING'), ('imaging','scalar','STRING'), ('electron_source','scalar','STRING'), ('acceleration_voltage','QuantityValue',None), ('cs','QuantityValue',None)]
                elif kind == 'Sample':
                    steps = [('overall_molecule','OverallMolecule',None), ('molecule','array','Molecule'), ('specimen','Specimen',None)]
                elif kind == 'Organizational':
                    steps = [('authors','array','Author'), ('funder','array','Funder')]
                elif kind == 'QuantityValue':
                    steps = [('unit','scalar','STRING'), ('value','scalar','NUMBER')]
                elif kind == 'Author':
                    steps = [('orcid','scalar','STRING'), ('country','scalar','STRING'), ('name_org','scalar','STRING'), ('type_org','scalar','ORGANIZATION'), ('name','scalar','STRING'), ('email','scalar','EMAIL'), ('work_phone','scalar','STRING')]
                elif kind == 'Molecule':
                    steps = [('name_mol','scalar','STRING'), ('molecular_type','scalar','STRING'), ('molecular_class','scalar','MOLECULE'), ('sequence','scalar','STRING'), ('natural_source','scalar','STRING'), ('taxonomy_id_source','scalar','STRING'), ('expression_system','scalar','STRING'), ('taxonomy_id_expression','scalar','STRING')]
                elif kind == 'OverallMolecule':
                    steps = [('molecular_type','scalar','STRING'), ('name_sample','scalar','STRING'), ('source','scalar','STRING'), ('assembly','scalar','ASSEMBLY')]
                elif kind == 'Specimen':
                    steps = [('ph','scalar','NUMBER'), ('vitrification','scalar','BOOLEAN'), ('vitrification_cryogen','scalar','STRING'), ('staining','scalar','BOOLEAN'), ('embedding','scalar','BOOLEAN'), ('shadowing','scalar','BOOLEAN')]
                elif kind in ('ChromaticAberrationCorrector', 'SphericalAberrationCorrector', 'Phaseplate'):
                    steps = [('used','scalar','BOOLEAN'), ('instrument_type','scalar','STRING')]
                elif kind == 'EnergyFilter':
                    steps = [('used','scalar','BOOLEAN'), ('width','scalar','INTEGER')]
                elif kind == 'Ligand':
                    steps = [('present','scalar','BOOLEAN')]
                else:
                    steps = []
                seen = [json.dumps(step[0]) for step in steps]
                if steps:
                    stack.append(('tail', (kind, seen)))
                    for i in range(len(steps)-1, -1, -1):
                        key, target, argument = steps[i]
                        stack.append((target, argument))
                        stack.append(('literal', (',' if i else '') + json.dumps(key) + ':'))
                else:
                    "[EMPTY]" where REGEX(EMPTY, P['OBJECT_FIRST'])
                    if EMPTY != '}':
                        stack.append(('key', (kind, [])))
        return context.prompt[start:]
    """
