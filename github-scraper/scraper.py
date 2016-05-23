from github3 import login, GitHub
from getpass import getpass
import pickle
import os
from PyRepo import PyRepo
import time


#################################################
#                  CONFIG                       #
#################################################

# mode can be "new" or "recreate" - new creates a new corpus using the search criteria specified
# recreate will recreate a corpus from the provided dbFile
mode = "new"
outputDirectory = "/Volumes/SAMSUNG/pythonRepos"
dbFile = "cloned_repos.dat"
limit = 1000
githubUser = "avishkar58"
searchQuery = ""
min_stars = 100
language = "python"

#################################################


os.chdir(outputDirectory)


password = getpass('GitHub password for {0}: '.format(githubUser))
g = login(githubUser, password)

repos = []
if os.path.exists(dbFile):
    infile = open(dbFile)
    repos = pickle.load(infile)
    infile.close()

if mode == "new":
    query = searchQuery + (" " if len(searchQuery) > 0 else "") + "stars:>" + str(min_stars) + " language:" + language

    searchResults = g.search_repositories(query, number=limit, sort="forks")

    for result in searchResults:
        name = result.repository.name
        full_name = result.repository.full_name
        description = result.repository.description
        clone_url = result.repository.clone_url
        num_stars = result.repository.watchers
        num_forks = result.repository.forks_count
        created_at = result.repository.created_at
        pushed_at = result.repository.pushed_at

        repo = PyRepo(name, full_name, description, clone_url, time.time(), num_stars, num_forks, created_at, pushed_at)
        if repo in repos:
            print "Skipping %s because it has already been cloned" % repo
        else:
            try:
                repo.clone(outputDirectory)
                repos.append(repo)
                print "Cloned %s" % repo.details()

                outfile = open(dbFile, "w")
                pickle.dump(repos, outfile)
                outfile.close()

            except Exception, e:
                print "Failed to clone %s due to %s" % (repo, e)


if mode == "recreate":
    for repo in repos:
        repo.checkout(outputDirectory)
        print "Checked out: %s" % repo.details()












