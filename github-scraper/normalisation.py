import re
import ast
import pickle
import sys
import getopt
import astor
import os
import astwalker


def normalise(path, list_file):

    split = os.path.split(path)
    base = split[0]
    dirname = split[1]

    format_target_path = os.path.join(base, dirname + "_format")
    vars_target_path = os.path.join(base, dirname + "_vars")
    vars_format_target_path = os.path.join(base, dirname + "_vars_format")
    map_target_path = os.path.join(base, dirname + "_map")
    processed_file_path = os.path.join(path, "processed.txt")

    file_list = os.path.join(path, list_file)

    with open(file_list) as f:
        python_files = f.read().splitlines()

    # For debugging
    # python_files = ["debug/test.py"]
    # python_files = ["androguard/androguard/androguard/core/api_specific_resources/api_permission_mappings/api_permission_mappings_api14.py"]

    processed_files = []
    initial_processed = 0
    syntax_errors = []
    filenotfound_errors = []
    errors = []
    skipped = []

    if os.path.exists(processed_file_path):
        print("Found processed files from previous session, continuing...")
        with open(processed_file_path) as p:
            processed_files = p.read().splitlines()
            initial_processed = len(processed_files)

    def complete():
        write_output(processed_file_path, processed_files)
        print("Processed files: %d\nSyntax errors: %d\nFile not found errors: %d\nOther errors: %d\nSkipped: %d" %
              (len(processed_files) - initial_processed, len(syntax_errors),
               len(filenotfound_errors), len(errors), len(skipped)))

    for filename in python_files:
        if filename in processed_files:
            skipped.append(filename)
            continue

        error = False
        try:
            input_file = os.path.join(path, filename)
            format_target_file = os.path.join(format_target_path, filename)
            vars_target_file = os.path.join(vars_target_path, filename)
            vars_format_target_file = os.path.join(vars_format_target_path, filename)
            map_target_file = os.path.join(map_target_path, filename)

            print(filename)
            source, tree = get_source_tree(input_file)
        except SyntaxError:
            syntax_errors.append(filename)
            continue
        except FileNotFoundError:
            filenotfound_errors.append(filename)
            continue
        except KeyboardInterrupt:
            print("Keyboard interrupt, saving...")
            complete()
            sys.exit()
        except:
            print("Failed to parse %s due to %s" % (filename, sys.exc_info()[0]))
            errors.append((filename, sys.exc_info()[0]))
            continue

        # Format normalisation
        try:
            ast_source = astor.to_source(tree)
            writefile(format_target_file, ast_source)
        except KeyboardInterrupt:
            print("Keyboard interrupt, saving...")
            complete()
            sys.exit()
        except:
            print("Failed to process FORMAT Normalised file %s" % filename)
            print(sys.exc_info()[1])
            errors.append((filename, sys.exc_info()[0]))
            error = True

        # Variable normalisation by find and replace
        try:
            walker = astwalker.ASTWalker()
            # walker.randomise = False  # For debugging
            walker.walk(tree)
            new_source = replace_source(source, walker.names)
            writefile(vars_target_file, new_source)
        except KeyboardInterrupt:
            print("Keyboard interrupt, saving...")
            complete()
            sys.exit()
        except:
            print("Failed to process VARIABLE Normalised file %s" % filename)
            print("%s - %s" % (sys.exc_info()[0], sys.exc_info()[1]))
            error = True
            errors.append((filename, sys.exc_info()[0]))
            if len(python_files) == 1:
                raise

        # Write the variable mapping and AST for reference
        try:
            writemapping(walker.names, map_target_file + ".map")
            writefile(map_target_file + ".tree", astor.dump_tree(tree))
        except KeyboardInterrupt:
            print("Keyboard interrupt, saving...")
            complete()
            sys.exit()
        except:
            print("Failed to write MAP/TREE For %s" % filename)
            print(sys.exc_info()[0])
            errors.append((filename, sys.exc_info()[0]))
            error = True
            if len(python_files) == 1:
                raise

        # AST variable replacement and formatting
        try:
            walker.process_replace_queue()
            ast_source = astor.to_source(tree)
            writefile(vars_format_target_file, ast_source)
        except KeyboardInterrupt:
            print("Keyboard interrupt, saving...")
            complete()
            sys.exit()
        except:
            print("Failed to process VARIABLE AND FORMAT for file %s" % filename)
            print(sys.exc_info()[0])
            error = True
            if len(python_files) == 1:
                raise

        if not error:
            processed_files.append(filename)

    complete()

def write_output(processed_file_path, processed_files):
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
                if name is not None and name_dict[scope][typename][name] is not None:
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
    print('Usage: normalisation.py -p <data path> -l <list file>')


def main(argv):
    path = ''
    list_file = ''
    try:
        opts, args = getopt.getopt(argv, "hp:l:", ["path=", "list="])
    except getopt.GetoptError:
        printusage()
        raise

    for opt, arg in opts:
        if opt == '-h':
            printusage()
            sys.exit()
        elif opt in ("-p", "--path"):
            path = arg
        elif opt in ("-l", "--list"):
            list_file = arg

    if path == '' or list_file == '':
        printusage()
        sys.exit(2)

    normalise(path, list_file)

if __name__ == "__main__":
    main(sys.argv[1:])



