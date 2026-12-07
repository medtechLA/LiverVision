"""One patient-role definition shared by generator and segmentation stages."""
from __future__ import annotations

from livervision.io import require


def patient_id(value):
    value = str(value)
    require(value.isdigit(), f'Expected a numeric supplied patient/directory ID: {value!r}')
    return str(int(value))


def validate_groups(groups):
    require(len(groups) == 5 and all(groups), 'Need five nonempty patient groups')
    groups = [[patient_id(p) for p in group] for group in groups]
    flat = [p for group in groups for p in group]
    require(len(flat) == len(set(flat)), 'A patient occurs in more than one group')
    return groups


def roles(groups, fold):
    """Public fold is the generator fold: B=group[f], C=group[f+1]."""
    require(fold in range(5), 'Fold must be 0..4')
    groups = validate_groups(groups)
    b, c = groups[fold], groups[(fold + 1) % 5]
    a = sorted({p for group in groups for p in group} - set(b) - set(c), key=int)
    return dict(A=a, B=b, C=c)


def verify_role_contract(record, training, selection, final_test):
    a, b, c = (set(record[k]) for k in ('A', 'B', 'C'))
    require(a and b and c and not (a & b or a & c or b & c), 'A/B/C overlap or empty')
    require(set(training) <= a and set(selection) <= b and set(final_test) <= c,
            'Generator patients differ from A/B/C')


def segmentation_roles(record, training, final_test):
    require(set(training) == set(record['A']) | set(record['B']), 'Segmenter must use real A+B')
    require(set(final_test) == set(record['C']), 'Final segmentation test must be C')
    require(not set(training) & set(final_test), 'Segmentation training/test patient overlap')
