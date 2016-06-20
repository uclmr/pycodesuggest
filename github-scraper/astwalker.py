import itertools
import astor
import ast


class ASTWalker(astor.TreeWalk):

    def init_lists(self):
        self.ignore_names = ["self"]
        self._names = {}
        self._counters = {}
        self.scope_variables = ["function", "arg", "attribute", "var"]
        self.scope = ()
        self.queue = []

    def begin_scope(self, scope_name):
        self.scope = self.scope + (scope_name,)

    def end_scope(self):
        self.scope = self.scope[0:-1]

    def define_name(self, typename, name):
        if self.scope not in self._names:
            self._names[self.scope] = {}

        if typename not in self._names[self.scope]:
            self._names[self.scope][typename] = {}

        new_name = self.lookup_name(self.scope, self.scope_variables, name)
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

    def lookup_name(self, lookup_scope, typenames, name):
        for scope in [lookup_scope[:s] for s in range(len(lookup_scope)+1)]:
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
        if not name.startswith("__"):
            new_name = self.define_name("function", name)
            self.cur_node.name = new_name

        self.begin_scope(name)

    def post_FunctionDef(self):
        self.end_scope()

    def pre_ListComp(self):
        self.begin_scope("listcomp")

    def post_ListComp(self):
        self.check_and_replace(self.cur_node.elt)
        self.end_scope()

    def process_assign_target(self, target):
        all_targets = []
        if isinstance(target, ast.Name):
            all_targets.append(target)

        if isinstance(target, ast.Tuple):
            all_targets.extend(x for x in target.elts)

        for target in all_targets:
            if isinstance(target, ast.Name):
                new_name = self.define_name("var", target.id)
                target.id = new_name
            elif isinstance(target, ast.List):
                for name in target.elts:
                    new_name = self.define_name("var", name.id)
                    name.id = new_name

    def pre_comprehension(self):
        self.process_assign_target(self.cur_node.target)
        self.check_and_replace(self.cur_node.iter)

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
            self.queue.append((self.scope, self.scope_variables if typenames is None else typenames, candidate))
        elif hasattr(candidate, "elts"):
            for elt in candidate.elts:
                self.check_and_replace(elt, typenames=typenames)
        elif isinstance(candidate, ast.Starred):
            self.check_and_replace(candidate.value, typenames)

    def process_replace_queue(self):
        for scope, typenames, candidate in self.queue:
            target_name = self.lookup_name(scope, typenames, candidate.id)
            self.replace_name(candidate, target_name)

    def pre_BinOp(self):
        self.check_and_replace(self.cur_node.left)
        self.check_and_replace(self.cur_node.right)

    def pre_UnaryOp(self):
        self.check_and_replace(self.cur_node.operand)

    def pre_Subscript(self):
        self.check_and_replace(self.cur_node.value)

    def pre_Index(self):
        self.check_and_replace(self.cur_node.value)

    def pre_AugAssign(self):
        self.check_and_replace(self.cur_node.target)
        self.check_and_replace(self.cur_node.value)

    def pre_Attribute(self):
        if isinstance(self.cur_node.value, ast.Name) and self.cur_node.value.id == "self":
            new_name = self.define_name("attribute", self.cur_node.attr)
            self.cur_node.attr = new_name

        self.check_and_replace(self.cur_node.value)

    def pre_Slice(self):
        self.check_and_replace(self.cur_node.lower)
        self.check_and_replace(self.cur_node.upper)

    def pre_Compare(self):
        self.check_and_replace(self.cur_node.left)
        for comparator in self.cur_node.comparators:
            self.check_and_replace(comparator)

    def pre_Return(self):
        self.check_and_replace(self.cur_node.value)

    def pre_withitem(self):
        if hasattr(self.cur_node, "optional_vars") and isinstance(self.cur_node.optional_vars, ast.Name):
            new_name = self.define_name("var", self.cur_node.optional_vars.id)
            self.cur_node.optional_vars.id = new_name

    def pre_For(self):
        self.begin_scope("For")
        self.process_assign_target(self.cur_node.target)

    def post_For(self):
        self.end_scope()

    def pre_If(self):
        self.check_and_replace(self.cur_node.test)

    def pre_Call(self):
        if isinstance(self.cur_node.func, ast.Attribute):
            self.check_and_replace(self.cur_node.func.value)

        self.check_and_replace(self.cur_node.func)

        for arg in self.cur_node.args:
            self.check_and_replace(arg)

    def pre_Name(self):
        pass

    def pre_keyword(self):
        self.check_and_replace(self.cur_node.value)

    def print(self):
        print("Identifiers:\n%s" % "\n".join([x + "\t" + y for z in self.names for y in self.names[z] for x in self.names[z][y]]))

    @property
    def names(self):
        return self._names
