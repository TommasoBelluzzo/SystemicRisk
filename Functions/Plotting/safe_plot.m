% Executes a plotting function without interrupting analysis on failure.
%
% [INPUT]
% handle = A handle to the plotting function to be executed.
% analysis_directory = The destination directory for FIG files (optional).
%
% [OUTPUT]
% saved = The number of figures successfully saved.
% failed = The number of plotting or saving failures.
% exceptions = A cell array containing the original plotting or saving exceptions.
%
% [NOTES]
% Without a destination, successful figures remain open.
% With a destination, only figures owned by this plotting function are closed.

function [saved,failed,exceptions] = safe_plot(handle,analysis_directory)

    arguments
        handle (1,1) function_handle
        analysis_directory (1,1) string = ""
    end

    saved = 0;
    failed = 0;
    exceptions = {};
    name = func2str(handle);
    name = regexprep(name,'^@\([^)]*\)','');
    name = regexprep(name,'\([^)]*\)$','');

    try
        id = [upper(name) '-' upper(char(java.util.UUID.randomUUID()))];
    catch
        id = [upper(name) '-' char(string(tempname()))];
    end

    if (strlength(analysis_directory) > 0)
        cleanup = onCleanup(@()delete_owned_figures(id));
    end

    try
        handle(id);
        figures = findall(groot(),'Type','figure','Tag',id);

        for i = 1:numel(figures)
            format_literal_labels(figures(i));
        end
    catch exception
        failed = 1;
        exceptions{end+1} = exception;
        report_plot_failure(name,exception);
        delete_owned_figures(id);
        return;
    end

    if (strlength(analysis_directory) == 0)
        return;
    end

    figures = findall(groot(),'Type','figure','Tag',id);

    if (isempty(figures))
        failed = 1;
        warning('MATLAB:SystemicRisk','The plotting function ''%s'' did not produce a figure.',name);
        return;
    end

    for i = 1:numel(figures)
        f = figures(i);

        try
            if (~strcmp(f.WindowState,'maximized'))
                maximize_figure(f);
            end

            drawnow();
            filename = string(f.Name) + ".fig";
            destination = fullfile(analysis_directory,filename);
            publish_figure(f,destination);
            saved = saved + 1;
        catch exception
            failed = failed + 1;
            exceptions{end+1} = exception; %#ok<AGROW> 
            report_plot_failure(name,exception);
        end

        try
            if (isgraphics(f))
                delete(f);
            end
        catch exception
            warning('SystemicRisk:FigureCleanupFailed', ...
                'Cannot delete the analysis figure [%s]:\n%s', ...
                exception.identifier,getReport(exception,'extended','hyperlinks','off'));
        end
    end

    clear cleanup;

end

function format_literal_labels(f)

    axes_handles = findall(f,'-property','TickLabelInterpreter');
    for i = 1:numel(axes_handles)
        if (~strcmp(get(axes_handles(i),'Tag'),'SystemicRiskFormattedTickLabels'))
            set(axes_handles(i),'TickLabelInterpreter','none');
        end
    end

    types = {'text','legend'};

    for i = 1:numel(types)
        handles = findall(f,'Type',types{i});

        for j = 1:numel(handles)
            if (any(contains(string(get(handles(j),'String')),'_'),'all'))
                set(handles(j),'Interpreter','none');
            end
        end
    end

    charts = findall(f,'-property','DataTipTemplate');

    for i = 1:numel(charts)
        template = charts(i).DataTipTemplate;

        if (~isempty(template) && isprop(template,'Interpreter'))
            template.Interpreter = 'none';
        end
    end

end

function publish_figure(f,destination)

    if (isfile(destination) || isfolder(destination))
        error('SystemicRisk:OutputExists','The analysis figure already exists.');
    end

    stage_path = string(tempname(fileparts(destination))) + ".fig";
    cleanup = onCleanup(@()remove_file(stage_path));
    savefig(f,char(stage_path));
    [moved,message] = movefile(stage_path,destination);

    if (~moved)
        error('SystemicRisk:OutputWriteFailed','Cannot publish the analysis figure: %s',message);
    end

end

function remove_file(path)

    try
        if (isfile(path))
            delete(path);
        end
    catch exception
        warning('SystemicRisk:TemporaryFileCleanupFailed', ...
            'Cannot remove the temporary file "%s" [%s]:\n%s', ...
            path,exception.identifier,getReport(exception,'extended','hyperlinks','off'));
    end

end

function delete_owned_figures(id)

    try
        delete(findall(groot(),'Type','figure','Tag',id));
    catch exception
        warning('SystemicRisk:FigureCleanupFailed', ...
            'Cannot delete figures owned by "%s" [%s]:\n%s', ...
            id,exception.identifier,getReport(exception,'extended','hyperlinks','off'));
    end

end

function report_plot_failure(name,exception)

    warning('MATLAB:SystemicRisk','The following exception occurred in the plotting function ''%s'':\n%s', ...
        name,getReport(exception,'extended','hyperlinks','off'));

end
