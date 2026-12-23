
#IMAGES_ID=$1
#NAME=$2
#if [ $# -ne 2 ]; then
#    echo "error: need one argument describing your container name."
#    exit 1
#fi
docker run --name w00544044_OP_1221 --runtime=runc -u root -it -d --net=host --shm-size=512g \
    --privileged=true \
    -w /home \
    --entrypoint=bash \
    --device=/dev/davinci_manager \
    --device=/dev/hisi_hdc \
    --device=/dev/devmm_svm \
    --device /dev/davinci0 \
    --device /dev/davinci1 \
    --device /dev/davinci2 \
    --device /dev/davinci3 \
    --device /dev/davinci4 \
    --device /dev/davinci5 \
    --device /dev/davinci6 \
    --device /dev/davinci7 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /usr/local/sbin:/usr/local/sbin \
	-v /usr/local/ssl:/usr/local/ssl \
    -v /home:/home \
    -v /etc/hccn.conf:/etc/hccn.conf \
    -v /tmp:/tmp \
    -v /data:/data \
    -v /mnt:/mnt \
    -v /weights:/weights \
    -v /usr/share/zoneinfo/Asia/Shanghai:/etc/localtime \
	harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend:nightly-ci-main-a3-cann9.3.0_20261217171500-20261221-r367
    harbor.computing.lab.rnd.huawei.com/hisecr/vllm-ascend:nightly-ci-main-a3-openeuler-cann9.2.1-20261113-r96