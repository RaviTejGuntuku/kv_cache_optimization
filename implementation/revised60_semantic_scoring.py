"""Score source facts separately from free-form prose in the revised evaluation."""

from implementation import feature_coverage60_scoring, targeted_semantic_scoring


POLICY = 'revised60-facts-v1'

# Exclude prose by task and JSON pointer. Quoted values, domain labels, and
# identifiers remain facts even when they have JSON type string.
PROSE_FIELDS = {
    'M-eval-140': ('/structural_notes',),
    'M-eval-304': ('/maintenance_events/0/notes',),
    'M-eval-319': ('/edibility_notes',),
    'M-eval-324': ('/tasting_notes',),
    'B-kb_899_Normalized': ('/items/0/metadata/annotations/description',
                            '/items/1/metadata/annotations/description'),
    'B-kb_97_Normalized': ('/items/0/metadata/annotations/description',),
    'B-kb_859_Normalized': ('/items/0/metadata/annotations/description',),
}


def score(task, value):
    task_id = task['id']
    ignored = PROSE_FIELDS.get(task_id, ())
    if task_id in feature_coverage60_scoring.catalog()[0]:
        result = feature_coverage60_scoring.score(task, value)
    else:
        result = targeted_semantic_scoring.score(task, value, ignored_paths=ignored)
    return dict(result, scoring_policy=POLICY, excluded_prose_fields=list(ignored))
