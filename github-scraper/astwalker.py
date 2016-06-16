import itertools
import astor
import ast


class ASTWalker(astor.TreeWalk):

    def init_lists(self):
        self.ignore_names = ["self"]
        self._names = {}
        self._counters = {}
        self.scope_variables = ["arg", "attribute", "var"]
        self.scope = ()

    def begin_scope(self, scope_name):
        self.scope = self.scope + (scope_name,)

    def end_scope(self):
        self.scope = self.scope[0:-1]

    def define_name(self, typename, name):
        if self.scope not in self._names:
            self._names[self.scope] = {}

        if typename not in self._names[self.scope]:
            self._names[self.scope][typename] = {}

        new_name = self.lookup_name([typename], name)
        if new_name is not None:
            return new_name

        counter = self.get_counter(typename)
        new_name = typename + str(counter)
        self._names[self.scope][typename][name] = new_name

        return new_name

    def get_counter(self, typename):
        counter = 0
        for scope in [self.scope[:s] for s in reversed(range(len(self.scope)+1))]:
            if scope in self._counters and typename in self._counters[scope]:
                counter = self._counters[scope][typename]
                break

        counter += 1
        if self.scope not in self._counters:
            self._counters[self.scope] = {}

        self._counters[self.scope][typename] = counter
        return counter

    def lookup_name(self, typenames, name):
        for scope in [self.scope[:s] for s in range(len(self.scope)+1)]:
            if scope in self._names:
                for typename in typenames:
                    if typename in self._names[scope] and name in self._names[scope][typename]:
                        return self._names[scope][typename][name]

        return None

    def replace_name(self, name, target_name):
        if target_name is not None:
            name.id = target_name

    def pre_ClassDef(self):
        new_name = self.define_name("Class", self.cur_node.name)
        self.cur_node.name = new_name
        self.begin_scope(self.cur_node.name)

    def post_ClassDef(self):
        self.end_scope()

    def pre_FunctionDef(self):
        name = self.cur_node.name
        self.begin_scope(name)
        if not name.startswith("__"):
            new_name = self.define_name("function", name)
            self.cur_node.name = new_name

    def post_FunctionDef(self):
        self.end_scope()

    def pre_arguments(self):
        for arg in self.cur_node.args:
            new_name = self.define_name("arg", arg.arg)
            arg.arg = new_name

    def pre_Assign(self):
        all_targets = itertools.chain(
            [x for x in self.cur_node.targets if isinstance(x, ast.Name)],
            [y for x in self.cur_node.targets if isinstance(x, ast.Tuple) for y in x.elts]
        )

        for target in all_targets:
            new_name = self.define_name("var", target.id)
            target.id = new_name

        self.check_and_replace(self.cur_node.value)

    def pre_Tuple(self):
        for elt in self.cur_node.elts:
            self.check_and_replace(elt)

    def check_and_replace(self, candidate, typenames=None):
        if isinstance(candidate, ast.Name):
            target_name = self.lookup_name(self.scope_variables if typenames is None else typenames, candidate.id)
            self.replace_name(candidate, target_name)

    def pre_BinOp(self):
        self.check_and_replace(self.cur_node.left)
        self.check_and_replace(self.cur_node.right)

    def pre_UnaryOp(self):
        self.check_and_replace(self.cur_node.operand)

    def pre_Subscript(self):
        self.check_and_replace(self.cur_node.value)

    def pre_Attribute(self):
        if self.cur_node.value.id == "self":
            new_name = self.define_name("attribute", self.cur_node.attr)
            self.cur_node.attr = new_name

        target_name = self.lookup_name(self.scope_variables, self.cur_node.value.id)
        self.replace_name(self.cur_node.value, target_name)

    def pre_Slice(self):
        self.check_and_replace(self.cur_node.lower)
        self.check_and_replace(self.cur_node.upper)

    def pre_Compare(self):
        for comparator in self.cur_node.comparators:
            self.check_and_replace(comparator)

    def pre_Return(self):
        self.check_and_replace(self.cur_node.value)

    def pre_Call(self):
        if isinstance(self.cur_node.func, ast.Attribute):
            self.check_and_replace(self.cur_node.func.value)

        self.check_and_replace(self.cur_node.func, ["function"])

        for arg in self.cur_node.args:
            self.check_and_replace(arg)

    def pre_Name(self):
        pass

    def print(self):
        print("Identifiers:\n%s" % "\n".join([x + "\t" + y for z in self.names for y in self.names[z] for x in self.names[z][y]]))

    @property
    def names(self):
        return self._names
