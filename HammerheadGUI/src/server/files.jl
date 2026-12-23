# The folder listing behind the page's file dialogs. A browser gives a page no
# paths of local files, but the server runs on the user's machine and can list
# its folders.

# The folders that a dialog offers as starting points: the home folder, the
# working folder, and the drives or the root.
function _file_places()
    roots = Sys.iswindows() ? [string(d, ":\\") for d in 'A':'Z' if ispath(string(d, ":\\"))] : ["/"]
    return unique!(filter!(isdir, [homedir(), pwd(), roots...]))
end

"""
    list_folder(dir = "") -> Dict{String,Any}

List a folder for a file dialog: its absolute `path`, the `parent` folder (`""`
at a root), the `places` to start from, and the `entries`, folders first, each
with `name`, `folder`, and `size` in bytes. An empty `dir` lists the working
folder, and the path of a file lists the folder that holds it. Hidden entries
are left out. A folder that cannot be read throws an `ArgumentError`.
"""
function list_folder(dir::AbstractString = "")
    path = isempty(strip(dir)) ? pwd() : abspath(expanduser(String(strip(dir))))
    isfile(path) && (path = dirname(path))
    isdir(path) || throw(ArgumentError("no such folder: $path"))
    # without a trailing separator, except at a root, which is its own parent folder
    isempty(basename(path)) && (path = dirname(path))
    names = try
        readdir(path; sort = false)
    catch err
        throw(ArgumentError("cannot read $path: $(Controllers._errmsg(err))"))
    end
    folders, files = Any[], Any[]
    for name in names
        startswith(name, ".") && continue
        # an entry that cannot be examined (a broken link) is left out
        st = try
            stat(joinpath(path, name))
        catch
            continue
        end
        ispath(st) || continue
        folder = isdir(st)
        push!(folder ? folders : files,
              Dict{String,Any}("name" => name, "folder" => folder, "size" => folder ? 0 : Int(filesize(st))))
    end
    order(list) = sort!(list; by = e -> Controllers._natural_key(e["name"]))
    parent = dirname(path)
    return Dict{String,Any}("path" => path, "parent" => parent == path ? "" : parent,
                            "places" => _file_places(), "entries" => vcat(order(folders), order(files)))
end
