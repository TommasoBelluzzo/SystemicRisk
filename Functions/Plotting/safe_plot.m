% Executes a plotting function without interrupting analysis on failure.
%
% [INPUT]
% handle = A handle to the plotting function to be executed.
% analysis_directory = The destination directory for FIG files (optional).
% identifier = The dataset or measure family identifier.
% plot_index = The index of the plotting function within the analysis.
%
% [OUTPUT]
% saved = The number of figures successfully saved.
% failed = The number of plotting or saving failures.
%
% [NOTES]
% Without a destination, successful figures remain open for legacy Comparison.
% With a destination, only figures owned by this plotting function are closed.

function [saved,failed] = safe_plot(handle,analysis_directory,identifier,plot_index)

    arguments
        handle (1,1) function_handle
        analysis_directory (1,1) string = ""
        identifier (1,1) string = ""
        plot_index (1,1) double = 1
    end

    saved = 0;
    failed = 0;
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
    catch exception
        delete_owned_figures(id);
        failed = 1;
        report_plot_failure(name,exception);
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
            label = regexprep(lower(string(f.Name)),'[^a-z0-9]+','_');
            label = regexprep(label,'^_+|_+$','');

            if (strlength(label) == 0)
                label = "plot";
            end

            filename = sprintf('%s_%03d_%02d_%s.fig',identifier,plot_index,i,label);
            destination = fullfile(analysis_directory,filename);
            publish_figure(f,destination);
            saved = saved + 1;
        catch exception
            failed = failed + 1;
            report_plot_failure(name,exception);
        end

        if (isgraphics(f))
            delete(f);
        end
    end

    clear cleanup;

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

    if (isfile(path))
        delete(path);
    end

end

function delete_owned_figures(id)

    delete(findall(groot(),'Type','figure','Tag',id));

end

function report_plot_failure(name,e)

    try
        r = getReport(e,'Extended','Hyperlinks','off');
        r = strsplit(r,newline);
        r = cellfun(@(x)['  ' x],r,'UniformOutput',false);
        r = strjoin(r,newline);
        r = clear_text(r);

        warning('MATLAB:SystemicRisk',['The following exception occurred in the plotting function ''' name ''':' newline r]);
    catch
        warning('MATLAB:SystemicRisk',['The following exception occurred in the plotting function ''' name ''':' newline e.message]);
    end

end
