### 服务器安装 postgresql 并支持远程访问的步骤

##### 根据服务器系统安装postgresql

可直接参考 https://help.aliyun.com/zh/ecs/user-guide/build-a-primary-or-secondary-postgresql-architecture?spm=a2c4g.11186623.help-menu-25365.d_0_11_6_1_4.9e631e7f29I4eT&scm=20140722.H_53096._.OR_help-T_cn~zh-V_1

##### 检查服务器实例安全组放行入网方向 5432 的端口访问

##### 检查服务器防火墙是否限制 5432

##### 进入 postgresql 安装位置(/var/lib/pgsql/18/data)，修改 postgresql.conf 将服务监听 ip 设置为 *
```
listen_addresses = '*'
```

##### 进入psql，创建用于远程访问的用户并配置建表、查表等权限

##### 进入 postgresql 安装位置，修改 pg_hba.conf 文件将创建的用户添加到末尾

##### 重启 postgresql 服务

##### 以上都成功即可开始本地测试