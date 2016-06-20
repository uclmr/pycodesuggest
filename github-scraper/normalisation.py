import re
import ast
import pickle
import sys
import getopt
import astor
import os
import astwalker


def normalise(path):
    split = os.path.split(path)
    base = split[0]
    dirname = split[1]

    format_target_path = os.path.join(base, dirname + "_format")
    vars_target_path = os.path.join(base, dirname + "_vars")
    vars_format_target_path = os.path.join(base, dirname + "_vars_format")
    map_target_path = os.path.join(base, dirname + "_map")
    processed_file_path = os.path.join(path, "processed.txt")

    train_file = os.path.join(path, "train_files.txt")
    valid_file = os.path.join(path, "valid_files.txt")

    with open(train_file) as f:
        python_files = f.read().splitlines()

    with open(valid_file) as f:
        python_files.extend(f.read().splitlines())

    # python_files = ["neural-storyteller/search.py"]     # For debugging
    processed_files = []

    for filename in python_files:
        error = False
        try:
            input_file = os.path.join(path, filename)
            format_target_file = os.path.join(format_target_path, filename)
            vars_target_file = os.path.join(vars_target_path, filename)
            vars_format_target_file = os.path.join(vars_format_target_path, filename)
            map_target_file = os.path.join(map_target_path, filename)

            print(filename)
            source, tree = get_source_tree(input_file)
        except:
            print("Failed to parse %s - maybe a different version of Python" % filename)
            print(sys.exc_info()[0])
            continue

        # Format normalisation
        try:
            ast_source = astor.to_source(tree)
            writefile(format_target_file, ast_source)
        except:
            print("Failed to process FORMAT Normalised file %s" % filename)
            print(sys.exc_info()[0])
            error = True

        # Variable normalisation by find and replace
        try:
            walker = astwalker.ASTWalker()
            walker.walk(tree)
            new_source = replace_source(source, walker.names)
            writefile(vars_target_file, new_source)
        except:
            print("Failed to process VARIABLE Normalised file %s" % filename)
            print("%s - %s" % (sys.exc_info()[0], sys.exc_info()[1]))
            error = True
            if len(python_files) == 1:
                raise

        # Write the variable mapping and AST for reference
        try:
            writemapping(walker.names, map_target_file + ".map")
            writefile(map_target_file + ".tree", astor.dump_tree(tree))
        except:
            print("Failed to write MAP/TREE For %s" % filename)
            print(sys.exc_info()[0])
            error = True
            if len(python_files) == 1:
                raise

        # AST variable replacement and formatting
        try:
            walker.process_replace_queue()
            ast_source = astor.to_source(tree)
            writefile(vars_format_target_file, ast_source)
        except:
            print("Failed to process VARIABLE AND FORMAT for file %s" % filename)
            print(sys.exc_info()[0])
            error = True
            if len(python_files) == 1:
                raise

        if not error:
            processed_files.append(filename)

    with open(processed_file_path, "w") as f:
        f.writelines([p + "\n" for p in processed_files])


def writemapping(mapping, map_file):
    os.makedirs(os.path.dirname(map_file), exist_ok=True)
    with open(map_file, 'wb') as f:
        pickle.dump(mapping, f)


def writefile(target, source):
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(target, 'w') as f:
        f.write(source)


def replace_source(source, name_dict):
    replace_order = ["Class", "function", "attribute", "arg", "var"]
    for scope in name_dict:
        for typename in set(replace_order).intersection(name_dict[scope].keys()):
            for name in name_dict[scope][typename]:
                source = re.sub(r"\b" + name + r"\b", name_dict[scope][typename][name], source)

    return source


def get_source_tree(filename):
    with open(filename, 'r') as f:
        fstr = f.read()
    fstr = fstr.replace('\r\n', '\n').replace('\r', '\n')
    if not fstr.endswith('\n'):
        fstr += '\n'
    return fstr, ast.parse(fstr, filename=filename)


def printusage():
    print('Usage: normalisation.py -p <data path>')


def main(argv):
    path = ''
    try:
        opts, args = getopt.getopt(argv, "hp:", ["path="])
    except getopt.GetoptError:
        printusage()
        sys.exit(2)

    for opt, arg in opts:
        if opt == '-h':
            printusage()
            sys.exit()
        elif opt in ("-p", "--path"):
            path = arg

    if path == '':
        printusage()
        sys.exit(2)

    normalise(path)

if __name__ == "__main__":
    main(sys.argv[1:])



