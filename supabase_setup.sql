-- Run once inside the dedicated Autonomous AI Data Scientist Supabase project.
-- No administrator/service-role key goes in the application.
insert into storage.buckets (id, name, public, file_size_limit)
values ('scientist-workspaces','scientist-workspaces',false,26214400)
on conflict (id) do nothing;

create policy "scientist users list and read own files" on storage.objects
for select to authenticated
using (bucket_id = 'scientist-workspaces' and (storage.foldername(name))[1] = (select auth.uid()::text));
create policy "scientist users create own files" on storage.objects
for insert to authenticated
with check (bucket_id = 'scientist-workspaces' and (storage.foldername(name))[1] = (select auth.uid()::text));
create policy "scientist users update own files" on storage.objects
for update to authenticated
using (bucket_id = 'scientist-workspaces' and (storage.foldername(name))[1] = (select auth.uid()::text))
with check (bucket_id = 'scientist-workspaces' and (storage.foldername(name))[1] = (select auth.uid()::text));
create policy "scientist users delete own files" on storage.objects
for delete to authenticated
using (bucket_id = 'scientist-workspaces' and (storage.foldername(name))[1] = (select auth.uid()::text));
