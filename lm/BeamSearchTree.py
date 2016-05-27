class BeamSearchTreeNode(object):

    def __init__(self, token_id, state, probability):
        self._token_id = token_id
        self._state = state
        self._probability = probability
        self._children = []

    @property
    def token_id(self):
        return self._token_id

    @property
    def state(self):
        return self._state

    @property
    def probability(self):
        return self._probability

    @property
    def children(self):
        return self._children

    def add_child(self, child):
        self._children.append(child)

