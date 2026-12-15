function configuration = write_configuration(root,raw)

    path = fullfile(root,'configuration.json');
    file_id = fopen(path,'wb');
    assert(file_id ~= -1);
    cleanup = onCleanup(@()fclose(file_id));
    fwrite(file_id,unicode2native(jsonencode(raw),'UTF-8'),'uint8');
    clear cleanup;
    configuration = load_configuration(root,path);

end
