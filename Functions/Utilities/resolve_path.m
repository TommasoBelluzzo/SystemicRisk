% Resolves a relative path against a supplied root directory.

function path = resolve_path(path,project_root)

    arguments
        path {must_be_path_text}
        project_root {must_be_path_text}
    end

    if (~is_absolute_path(project_root))
        error('SystemicRisk:InvalidPath','The root path must be absolute.');
    end

    if (~is_absolute_path(path))
        if (ispc() && ~isempty(regexp(char(path),'^(?:[A-Za-z]:|[\\/])','once')))
            error('SystemicRisk:InvalidPath','Ambiguous Windows path "%s".',path);
        end

        path = fullfile(project_root,path);
    end

end
